"""
Core AI video generation pipeline.
Ported from the original notebook (plan -> image -> video -> evaluate -> stitch),
refactored into plain functions so a UI (Streamlit) can call them and show progress.

This module does NOT know about Streamlit. It just does the work and reports
progress through an optional `on_status(message)` callback, and returns/yields
data the UI can render (image paths, video paths, scores).
"""

import json
import os
import re
import shutil
import subprocess
import time
from io import BytesIO

import httpx

from google import genai
from google.genai import types as genai_types
from google.genai.types import GenerateVideosConfig, GenerateContentConfig, ImageConfig


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _find_ffmpeg_binary(name: str) -> str:
    """Resolve the ffmpeg/ffprobe binary reliably instead of trusting
    whatever PATH the process happens to have been launched with. A
    background/nohup server launch, or a plain `python3 server.py` from a
    shell whose profile never added Homebrew's bin directory, can end up
    with a PATH that's missing it entirely even though ffmpeg IS
    installed -- causing every ffmpeg/ffprobe subprocess call to fail
    with FileNotFoundError (observed in practice). Falls back to the
    common Homebrew install locations (Apple Silicon and Intel) if a
    plain PATH lookup comes up empty."""
    found = shutil.which(name)
    if found:
        return found
    for candidate in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if os.path.exists(candidate):
            return candidate
    return name  # let subprocess raise its normal FileNotFoundError


FFMPEG = _find_ffmpeg_binary("ffmpeg")
FFPROBE = _find_ffmpeg_binary("ffprobe")


class GenerationCancelled(Exception):
    """Raised when a user-requested stop is detected mid-pipeline."""
    pass


def _check_cancel(cancel_check, where: str) -> None:
    if cancel_check and cancel_check():
        raise GenerationCancelled(f"Cancelled by user ({where}).")


SONG_WORDS_PER_SCENE = 18  # words-per-8s-scene budget for Song/MusicalSong custom scripts (see run_pipeline)
# Was bumped to 30 ("max savings") for lower Veo cost, but that packed
# lyrics too densely into each fixed 8-second clip -- the sung pace came
# out audibly rushed (reported as "the song sounds like it's playing at
# 2x"). Reverted to the original, comfortably-singable default; cost was
# a real tradeoff here and singing quality lost.

_SECTION_KEYWORDS = (
    r"verse|chorus|pre-?chorus|bridge|intro|outro\s+tag|outro|hook|refrain|"
    r"final\s+tag|tag|interlude|breakdown|coda|ending"
)
_SECTION_LABEL_RE = re.compile(
    # Trailing colon is optional -- "Verse 1:" and "Verse 2" (or "Chorus
    # (the hook -- repeats)" with no colon at all) are both understood as
    # a structure label, not literal lyrics, as long as the WHOLE line is
    # just the keyword (+ optional number/parenthetical) and nothing else
    # (the trailing $ anchor is what keeps this from false-matching a real
    # lyric line that happens to start with one of these words).
    rf"^\(?\s*({_SECTION_KEYWORDS})\s*(\d*)\s*(?:\([^)]*\))?\s*:?\s*\)?$",
    re.IGNORECASE,
)
_SECTION_REPEAT_RE = re.compile(
    rf"^\(\s*({_SECTION_KEYWORDS})\s*(\d*)\s*\)$",
    re.IGNORECASE,
)


def _normalize_section_key(keyword: str, number: str) -> str:
    keyword = re.sub(r"\s+", " ", keyword.strip().lower())
    keyword = re.sub(r"^pre[\s-]*chorus$", "prechorus", keyword)
    return f"{keyword} {number}".strip() if number else keyword


def expand_song_structure(script: str) -> str:
    """Understand lead-sheet style structure markers in a script instead of
    treating every non-blank line as literal sung content: section labels
    like "Chorus (sticky anchor):", "Verse 1:", "Final tag:" are structure
    markers (stripped, never sung), and a bare repeat reference like
    "(Chorus)" means "sing that section again" -- it's expanded into the
    actual lines of that section, not sung literally as the words "chorus".
    Returns the flat, expanded lyric text (labels gone, repeats expanded,
    original wording otherwise untouched) -- unchanged if no markers are
    found, so a plain script with no Verse/Chorus labels behaves exactly
    as before."""
    raw_lines = [ln.strip() for ln in (script or "").splitlines()]
    has_markers = any(
        _SECTION_LABEL_RE.match(ln) or _SECTION_REPEAT_RE.match(ln)
        for ln in raw_lines if ln
    )
    if not has_markers:
        return script or ""

    sections = {}
    current_section = None
    output_lines = []

    for line in raw_lines:
        if not line:
            continue

        label_match = _SECTION_LABEL_RE.match(line)
        if label_match:
            current_section = _normalize_section_key(label_match.group(1), label_match.group(2))
            sections.setdefault(current_section, [])
            continue

        repeat_match = _SECTION_REPEAT_RE.match(line)
        if repeat_match:
            key = _normalize_section_key(repeat_match.group(1), repeat_match.group(2))
            if key in sections and sections[key]:
                output_lines.extend(sections[key])
                continue
            # Unknown/empty reference -- fall through and treat as a
            # literal line rather than silently dropping the content.

        output_lines.append(line)
        if current_section is not None:
            sections[current_section].append(line)

    return "\n".join(output_lines)


_QUOTE_RE = re.compile(r'["“]([^"”]+)["”]')
_ROUND_OR_TAG_RE = re.compile(r"(round\s+\d+|(?:final\s+)?tag)\s*:", re.IGNORECASE)


def parse_game_script(script: str):
    """Parse a pre-written "what's missing"-style memory game script (like
    a "Round 1: <objects>. <hide mechanic>. <reveal>. "<reveal line>"" plus
    an optional repeated "anchor chant") into scene specs, instead of
    chopping it up as flat prose. Recognizes:
      - a standalone quoted anchor chant appearing before the first
        Round/Tag label -- a ritual cue meant to be repeated identically
        before every round, not written out per round -- so it's reused as
        the SETUP narration for each round automatically
      - "Round N: ..." sections -- each becomes two scenes: a SETUP scene
        (the anchor chant, with the round's object list as visual context)
        and a REVEAL scene (the round's own quoted line, with what
        happened as visual context); the non-quoted stage direction is
        context for the visual only, never spoken
      - "Tag:" / "Final tag:" -- one closing scene
      - anything after the last Round/Tag section (e.g. design notes
        explaining the difficulty curve) is not spoken content and is
        dropped
    Returns a list of {"narration": str, "context": str, "role": str}
    dicts (role is "setup"/"reveal"/"tag"), or None if no "Round N:"/"Tag:"
    labels are found at all, so the caller can fall back to generic
    word-based splitting for a script that isn't in this format.
    """
    text = (script or "").strip()
    if not text:
        return None

    matches = list(_ROUND_OR_TAG_RE.finditer(text))
    if not matches:
        return None

    preamble = text[:matches[0].start()]
    anchor_match = _QUOTE_RE.search(preamble)
    anchor_chant = clean(anchor_match.group(1)) if anchor_match else None

    scenes = []
    for idx, m in enumerate(matches):
        is_tag = "tag" in m.group(1).lower()
        section_start = m.end()
        section_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        section_text = text[section_start:section_end].strip()

        quote_matches = list(_QUOTE_RE.finditer(section_text))
        quoted = [clean(q.group(1)) for q in quote_matches]
        # Stage direction is only the text BEFORE the section's last quoted
        # line -- anything after it (e.g. a trailing "why this works"
        # paragraph following the closing Tag line) is not part of this
        # section's scene and must never leak in as visual context.
        prefix = section_text[:quote_matches[-1].start()] if quote_matches else section_text
        stage_direction = clean(_QUOTE_RE.sub("", prefix))

        if is_tag:
            line = quoted[0] if quoted else stage_direction
            if line:
                scenes.append({"narration": line, "context": stage_direction, "role": "tag"})
            continue

        reveal_line = quoted[-1] if quoted else stage_direction
        round_num_match = re.search(r"\d+", m.group(1))
        round_announcement = f"Round {round_num_match.group(0)}!" if round_num_match else None

        if anchor_chant:
            setup_narration = (
                f"{round_announcement} {anchor_chant}" if round_announcement else anchor_chant
            )
            scenes.append({
                "narration": setup_narration,
                "context": f"The objects for this round: {stage_direction}" if stage_direction else "",
                "role": "setup",
            })

        reveal_context = f"What just happened this round: {stage_direction}" if stage_direction else ""
        reveal_context += (
            " Hold on this reveal moment in silence for a beat first -- a "
            "suspenseful pause -- before the line is delivered, giving the "
            "viewer a moment to guess before hearing the answer."
        )
        scenes.append({
            "narration": reveal_line,
            "context": reveal_context.strip(),
            "role": "reveal",
        })

    return scenes or None


_HEADER_RE = re.compile(r"^#{1,6}\s")
_SONG_CUE_RE = re.compile(
    r"^(?:[^\w\s]{1,2}\s*)?"
    r"((?:call\s*(?:&|and)\s*response|repeating\s+anchor|final\s+hook|"
    r"hook|anchor|chant|response)\b[^:]*)"
    r":\s*(.*)$",
    re.IGNORECASE,
)


def parse_annotated_song_script(script: str, words_per_scene: int = 18,
                                 min_scenes: int = 1, max_scenes: int = 40):
    """Parse a lyrics script that mixes sung stanza lines with inline
    stage-direction cues for a chant/hook/call-and-response moment (e.g.
    'HOOK (Kids chant this): "PAINT, PAINT, PAINT, it\\'s okay!"' or
    'CALL & RESPONSE: Kids say "Don\\'t give up!" (participatory)') --
    the cue label and any surrounding stage direction is never spoken,
    only the quoted chant text is. A cue whose quoted text is on the
    following line(s) instead of inline (label alone on its line, ending
    in a colon) is also understood.

    Any content from the first Markdown heading line (e.g. "# ..." or
    "## ...") onward is treated as trailing documentation/design notes,
    not spoken content, and dropped -- a common pattern when a script is
    pasted alongside its own "why this works" rationale write-up, which
    would otherwise get sung as if it were more lyrics.

    Every scene is a real (costly) Veo clip, so a chant/hook line is fed
    into the SAME continuous word-budget packer as the surrounding stanza
    lines (see _pack_lines_into_scenes) rather than always being forced
    into its own dedicated scene -- a short chant like "Don't give up!"
    merges with whatever stanza line it lands next to when it fits,
    instead of wasting a whole extra clip on three words.

    Returns a flat, ordered list of narration strings, or None if the
    script contains no recognizable cue lines at all, so the caller can
    fall back to plain word-based splitting for a script that isn't in
    this format."""
    text = (script or "").strip()
    if not text:
        return None

    lines = text.splitlines()
    header_idx = next(
        (i for i, ln in enumerate(lines) if _HEADER_RE.match(ln.strip())),
        len(lines),
    )
    lines = lines[:header_idx]

    if not any(_SONG_CUE_RE.match(ln.strip()) for ln in lines if ln.strip()):
        return None

    atomic_lines = []

    def add_stanza_line(raw_line):
        words = raw_line.split()
        if len(words) <= words_per_scene:
            atomic_lines.append(raw_line)
        else:
            for k in range(0, len(words), words_per_scene):
                atomic_lines.append(" ".join(words[k:k + words_per_scene]))

    i = 0
    while i < len(lines):
        raw = lines[i].strip()
        if not raw:
            i += 1
            continue
        cue_match = _SONG_CUE_RE.match(raw)
        if cue_match:
            rest = cue_match.group(2).strip()
            quote_matches = list(_QUOTE_RE.finditer(rest))
            if quote_matches:
                chant = clean(" ".join(q.group(1) for q in quote_matches))
                if chant:
                    atomic_lines.append(chant)
            else:
                # No quote on the cue line itself -- look for it on the
                # following line(s) instead (a label alone on its own
                # line, quote starting on the next).
                collected = []
                j = i + 1
                while j < len(lines):
                    nxt = lines[j].strip()
                    if not nxt:
                        break
                    nxt_quotes = list(_QUOTE_RE.finditer(nxt))
                    if not nxt_quotes:
                        break
                    collected.extend(q.group(1) for q in nxt_quotes)
                    j += 1
                if collected:
                    atomic_lines.append(clean(" ".join(collected)))
                    i = j - 1
            i += 1
            continue
        add_stanza_line(raw)
        i += 1

    return _pack_lines_into_scenes(atomic_lines, words_per_scene, min_scenes, max_scenes) or None


def split_script_into_scenes(script: str, words_per_scene: int = 18,
                              min_scenes: int = 1, max_scenes: int = 40) -> list:
    """Deterministically split a user-supplied script/lyrics into per-scene
    narration chunks, preserving every word verbatim -- no LLM involved in
    the splitting, so nothing can be silently dropped, paraphrased, or
    truncated the way it could when an LLM was trusted to split the script
    itself.

    Each scene is a real (costly) Veo clip, so short consecutive lines are
    greedily packed together up to words_per_scene words per scene -- e.g.
    three short lines like "Hop hop hop" / "Knock knock knock" / "Splash
    splash splash" share ONE scene instead of costing three -- rather than
    always giving every line its own scene regardless of length. A single
    line longer than words_per_scene is further split by word count so no
    chunk badly exceeds it (the ~20-words-sung-in-8-seconds pacing used
    elsewhere in this pipeline). If the script is so long that even fully
    packed scenes would exceed max_scenes, the smallest neighboring chunks
    are merged further (never dropped) until at or under the cap.

    Understands lead-sheet structure first (see expand_song_structure):
    "Verse 1:" / "Chorus:" / etc. labels are stripped rather than sung
    literally, and "(Chorus)" repeat references are expanded into that
    section's actual lines.
    """
    script = expand_song_structure(script)
    lines = [ln.strip() for ln in (script or "").splitlines() if ln.strip()]
    if not lines:
        return []

    atomic_lines = []
    for line in lines:
        words = line.split()
        if len(words) <= words_per_scene:
            atomic_lines.append(line)
        else:
            for i in range(0, len(words), words_per_scene):
                atomic_lines.append(" ".join(words[i:i + words_per_scene]))

    return _pack_lines_into_scenes(atomic_lines, words_per_scene, min_scenes, max_scenes)


def _pack_lines_into_scenes(atomic_lines: list, words_per_scene: int,
                             min_scenes: int, max_scenes: int) -> list:
    """Greedily pack a flat sequence of lines into scenes up to
    words_per_scene words each -- shared by split_script_into_scenes and
    parse_annotated_song_script so that a chant/hook cue is just another
    line in the same continuous stream, free to merge with whatever
    stanza content it lands next to, rather than always forcing its own
    dedicated (costly) scene regardless of how short it is."""
    chunks = []
    current_lines = []
    current_word_count = 0
    for line in atomic_lines:
        line_word_count = len(line.split())
        if current_lines and current_word_count + line_word_count > words_per_scene:
            chunks.append(" ".join(current_lines))
            current_lines = []
            current_word_count = 0
        current_lines.append(line)
        current_word_count += line_word_count
    if current_lines:
        chunks.append(" ".join(current_lines))

    while len(chunks) > max_scenes and len(chunks) > 1:
        merge_at = min(
            range(len(chunks) - 1),
            key=lambda i: len((chunks[i] + " " + chunks[i + 1]).split()),
        )
        chunks[merge_at] = chunks[merge_at] + " " + chunks[merge_at + 1]
        del chunks[merge_at + 1]

    if len(chunks) < min_scenes and chunks:
        chunks = [" ".join(chunks)]

    return chunks


def estimate_scenes_from_script(script: str, words_per_scene: int = 18,
                                 min_scenes: int = 1, max_scenes: int = 40) -> int:
    """Number of scenes split_script_into_scenes would produce for this
    script -- used for UI previews (e.g. disabling the manual scene-count
    field) so the shown estimate always matches what will actually run."""
    return max(min_scenes, len(split_script_into_scenes(
        script, words_per_scene, min_scenes, max_scenes,
    )) or min_scenes)


_EMOJI_RE = re.compile(
    "["
    "\U0001F1E6-\U0001F1FF"  # regional indicator symbols (flag emoji)
    "\U0001F300-\U0001F5FF"  # misc symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F700-\U0001F77F"  # alchemical symbols
    "\U0001F780-\U0001F7FF"  # geometric shapes extended
    "\U0001F800-\U0001F8FF"  # supplemental arrows-C
    "\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
    "\U0001FA00-\U0001FA6F"  # chess symbols
    "\U0001FA70-\U0001FAFF"  # symbols & pictographs extended-A
    "\U00002600-\U000026FF"  # misc symbols
    "\U00002700-\U000027BF"  # dingbats
    "\U00002B00-\U00002BFF"  # misc symbols & arrows
    "\U0000FE0F"              # variation selector-16 (emoji presentation)
    "\U0000200D"              # zero-width joiner (composite emoji)
    "]+"
)


def clean(text: str) -> str:
    """Collapse whitespace/newlines so prompts stay tidy, and strip emoji.

    This text ultimately gets spoken aloud (TTS narration, or read as a
    speech instruction by Veo) -- an emoji surviving into that path gets
    voiced as its literal Unicode name ("red heart", "party popper"),
    which sounds broken, not charming. Stripped here rather than only at
    the narration call sites since `clean` is the one choke point nearly
    every piece of narration/dialogue text (LLM-written or user-pasted)
    passes through in both pipeline.py and podcast.py."""
    text = _EMOJI_RE.sub("", text)
    return " ".join(text.split())


def _with_backoff(func, *args, on_status=None, max_attempts=5, base_delay=10, **kwargs):
    """Call func(*args, **kwargs), retrying with exponential backoff on 429/
    RESOURCE_EXHAUSTED rate-limit errors as well as raw network-transport
    blips (connection reset, read timeout, remote end closed connection,
    etc. -- httpx.TransportError covers all of these) since a dropped TCP
    connection mid-request is a transient environment issue, not a real
    generation failure, and shouldn't crash an otherwise-successful run.
    Any other exception is raised immediately."""
    delay = base_delay
    for attempt in range(1, max_attempts + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            msg = str(e)
            is_rate_limit = "RESOURCE_EXHAUSTED" in msg or "429" in msg
            is_network_blip = isinstance(e, httpx.TransportError)
            if not is_rate_limit and not is_network_blip:
                raise
            if attempt == max_attempts:
                raise
            if on_status:
                reason = "Rate limited by Vertex AI (429)" if is_rate_limit else f"Network error ({msg})"
                on_status(f"{reason} - waiting {delay}s before retry ({attempt}/{max_attempts})...")
            time.sleep(delay)
            delay = min(delay * 2, 120)


def extract_image(response):
    """Pull the first inline image out of a Gemini response, or None."""
    from PIL import Image
    for part in response.candidates[0].content.parts:
        if getattr(part, "inline_data", None):
            return Image.open(BytesIO(part.inline_data.data))
    return None


def make_client(project_id: str, location: str) -> genai.Client:
    """Create the Vertex AI Gemini client. Assumes `gcloud auth application-default
    login` has already been run on this machine (same as the notebook).

    A client-level timeout is set because the SDK has none by default --
    without it, a single stalled request (network hiccup, API-side stall)
    blocks that call FOREVER with no exception ever raised, so _with_backoff
    never gets a chance to retry and the whole generation just silently
    hangs (observed: stuck on one scene's image call for 25+ minutes with
    no further progress). 120s comfortably covers legitimate slow responses
    for these normally-fast calls (image/text generation, Veo job
    submission, operation-status polling -- NOT the actual multi-minute
    video render, which the caller waits out via its own polling loop, not
    by blocking on one HTTP call) while still failing fast enough for
    httpx's resulting timeout error -- an httpx.TransportError subclass --
    to be caught and retried automatically."""
    return genai.Client(
        vertexai=True, project=project_id, location=location,
        http_options=genai_types.HttpOptions(timeout=120_000),
    )


# --------------------------------------------------------------------------
# Series continuity (Part 1 today, Part 2 tomorrow, same characters/story)
# --------------------------------------------------------------------------
# Each series gets a persistent folder under series_data/ (NOT the temp
# out_dir, which may be wiped between runs) holding the last part's character
# reference image plus a running text recap of the story so far. Both are
# reloaded automatically next time the same series name is used.

SERIES_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "series_data")


def slugify_series_name(series_name: str) -> str:
    """Turn a human-friendly series name into a safe folder name."""
    slug = re.sub(r"[^a-z0-9]+", "_", series_name.strip().lower()).strip("_")
    return slug or "series"


def series_dir_for(series_name: str) -> str:
    return os.path.join(SERIES_DATA_DIR, slugify_series_name(series_name))


def load_series_state(series_dir: str) -> dict:
    """Returns {"part_number": int, "recap": str|None}. part_number is the
    number of parts already generated (0 if this series is new)."""
    state_path = os.path.join(series_dir, "state.json")
    if os.path.exists(state_path):
        with open(state_path) as f:
            return json.load(f)
    return {"part_number": 0, "recap": None}


def save_series_state(series_dir: str, part_number: int, recap: str) -> None:
    os.makedirs(series_dir, exist_ok=True)
    with open(os.path.join(series_dir, "state.json"), "w") as f:
        json.dump({"part_number": part_number, "recap": recap}, f)


def generate_recap(client, model: str, scene_plans: list, previous_recap: str = None,
                    on_status=None) -> str:
    """Summarize this part's events into a short running recap, folding in the
    previous recap (if any) so it stays a single coherent summary rather than
    growing unboundedly across many parts."""
    events = "\n".join(
        f"- {s.get('narration_script') or s.get('visual_description')}" for s in scene_plans
    )
    prior = f"The story so far (previous parts): {previous_recap}\n\n" if previous_recap else ""
    prompt = f"""
    {prior}This latest part's events, scene by scene:
    {events}

    Write a concise 3-5 sentence recap, in third person plain prose (not a
    script or lyrics), combining the story so far with what just happened in
    this latest part. It will be given to an AI as context to continue the
    story in the next part, so include character names, setting, and where
    the story left off. Return ONLY the recap text, no preamble, no markdown.
    """.strip()

    response = _with_backoff(
        client.models.generate_content, model=model, contents=prompt, on_status=on_status,
    )
    return clean(response.text.strip())


# --------------------------------------------------------------------------
# Tool 1: plan_scenes
# --------------------------------------------------------------------------

def plan_scenes(client, model: str, brief: str, num_scenes: int, voice_profile: str,
                 script_chunks: list = None, character_constraint: str = None,
                 narration_language: str = "English", content_type: str = "Song",
                 previous_recap: str = None, on_status=None) -> list:
    """Break a text brief into scene plans (visual description, narration, camera motion).

    If `script_chunks` is provided (one pre-split narration string per scene,
    from split_script_into_scenes -- deterministic, not LLM-split), the model
    is only asked to write a matching visual_description/camera_motion/
    sound_design per chunk; narration_script is then force-set from the
    chunks afterward regardless of what the model returned, so a script can
    never come out dropped, shortened, or paraphrased.

    `character_constraint` controls what kind of characters populate each scene
    (e.g. animal characters vs. stylized human characters). Defaults to
    animal-only, which is the safest choice against Veo's person/face filter.

    `narration_language` controls what language invented narration is written in
    (e.g. "English" or "Hindi"). Has no effect when `script` is provided --
    a custom script is always used exactly as typed.

    `content_type` is "Song" (default) for a Cocomelon-style sung nursery rhyme,
    "Story" for a spoken narrative with a continuous plot across scenes
    (bedtime story / fable style, not rhyming, not sung), "Game" for a
    series of self-contained "spot it / find it" guessing rounds (like "Find
    the Balloon") -- each scene is its own round, not a continuing plot --
    or "MusicalSong", which plans scenes exactly like "Song" but signals
    run_pipeline to also generate and mix in real instrumental background
    music (see run_pipeline).

    `previous_recap`, if given, is a short summary of prior parts in an
    ongoing series -- this part is written as a continuation of it instead
    of a fresh, unrelated video.
    """
    if not character_constraint:
        character_constraint = "friendly animal characters (no human children or people)"
    is_story = content_type == "Story"
    is_game = content_type == "Game"
    is_game_script = bool(is_game and script_chunks and isinstance(script_chunks[0], dict))

    if is_game_script:
        role_labels = {
            "setup": "SETUP (objects visible, about to be hidden)",
            "reveal": "REVEAL (just uncovered, one object now missing)",
            "tag": "CLOSING TAG",
        }
        numbered_chunks = "\n".join(
            f'    {i + 1}. [{role_labels.get(c.get("role"), "")}] Spoken line: "{c["narration"]}"'
            + (f'\n       Context (NOT spoken -- for the visual only): {c["context"]}' if c.get("context") else "")
            for i, c in enumerate(script_chunks)
        )
        script_instructions = f"""
    This is a fixed script -- the narration_script for each scene is ALREADY
    decided (listed below) and is not yours to write, shorten, or reword.
    Scene N's narration_script and visual context are:
{numbered_chunks}
    - narration_script: for scene N, repeat the spoken line above exactly,
      verbatim, character-for-character -- ignore the "Context" line, it is
      not spoken"""
    elif script_chunks:
        numbered_chunks = "\n".join(f'    {i + 1}. "{chunk}"' for i, chunk in enumerate(script_chunks))
        script_instructions = f"""
    This is a fixed script -- the narration_script for each scene is ALREADY
    decided (listed below) and is not yours to write, shorten, or reword.
    Scene N's narration_script (for your own reference, to write a matching
    visual_description) is:
{numbered_chunks}
    - narration_script: for scene N, repeat item N above exactly,
      verbatim, character-for-character"""
    elif is_story:
        script_instructions = f"""
    - narration_script: exactly ~20-25 words of natural, calmly-paced spoken
      narration (not rhyming, not sung) that continues the story from the
      previous scene, written in {narration_language} (use {narration_language}
      script/spelling suitable for a native speaker to read aloud, not a
      transliteration), sized to be read aloud in 8 seconds"""
    elif is_game:
        script_instructions = f"""
    - narration_script: ~15-20 words total, written in {narration_language}
      (use {narration_language} script/spelling suitable for a native speaker
      to read aloud, not a transliteration): a short, playful question
      inviting the viewer to spot the target (e.g. "Can you find the balloon
      with a star on it? Look closely!"), followed by a brief cheerful reveal
      line (e.g. "There it is!"), sized to fit 8 seconds"""
    else:
        script_instructions = f"""
    - narration_script: exactly ~20 words of simple, rhyming sing-along lyrics
      that can be sung in 8 seconds, written in {narration_language} (use
      {narration_language} script/spelling suitable for a native speaker to
      read aloud, not a transliteration)"""

    if is_game_script:
        framing = f"""
    This is a pre-written "what's missing" memory game -- {num_scenes}
    scenes total, alternating SETUP and REVEAL moments across rounds (plus
    a closing tag scene). The narration for every scene is already fixed
    (see below); your only job is to write a visual_description for each
    scene that matches its role. Every scene shows exactly ONE moment in
    time, as a single continuous shot -- NEVER split the image into two
    shelves/rows/tiers, multiple panels, a grid, or any kind of side-by-side
    or before/after comparison showing two different moments at once.
    - For a SETUP scene: name and count the exact objects listed in this
      scene's context, and describe EVERY one of them individually and
      explicitly (e.g. "a red ball, a yellow banana, AND a blue cup" --
      not "some toys" or "a few objects") so none gets silently left out.
      All objects must be fully present, normal, and undisturbed -- nothing
      missing, no empty gaps, no sparkle/glow/highlight effects of any kind
      anywhere in this scene (those belong ONLY in the REVEAL scene, never
      here), {character_constraint} about to cover them (e.g. with a
      blanket coming down). Do not depict or hint at the reveal in this
      scene at all.
    - For a REVEAL scene: name and count the exact SURVIVING objects from
      the context individually and explicitly (all of them except the one
      that's gone), with the specific object named in the context now
      visibly MISSING from the group -- ideally rearranged if the context
      mentions them moving. Show only this AFTER moment -- not the earlier
      SETUP moment, and not both at once. The visual_description must also
      build in a brief suspenseful pause -- the camera holding on the
      reveal in silence for a beat -- BEFORE the line is delivered, so the
      viewer gets a moment to guess before hearing the answer, not an
      instant cut to speech.
    - For the CLOSING TAG scene: a warm, celebratory closing shot.
    Game theme: {brief}"""
    elif is_story:
        framing = f"""
    Break this into {num_scenes} scenes telling ONE continuous children's
    story, in the style of a gentle animated bedtime story / fable -- not a
    song. There must be a clear beginning (scene 1 sets up the character(s)
    and situation), middle (a small problem, adventure, or lesson unfolds),
    and end (scene {num_scenes} resolves it warmly). Keep the same character
    name(s), setting, and plot progressing logically and consistently from
    scene 1 through scene {num_scenes} -- these are sequential chapters of one
    story, not independent unrelated vignettes.
    Story idea: {brief}"""
    elif is_game:
        framing = f"""
    Break this into {num_scenes} independent mini-game rounds for a
    children's "spot it / find it" guessing video (like "Find the Balloon").
    Each round is self-contained, not a continuing story. For each round,
    design a simple visual challenge a toddler could plausibly solve by
    looking closely: describe a scene with 3-6 similar-looking decoy objects
    plus ONE target that differs by a single, clearly stated, unambiguous
    visual trait (a distinct color, pattern, or shape -- e.g. "the balloon
    with a gold star" or "the only blue duck among yellow ducks"). Avoid
    asks that require an exact count or position (e.g. "the 4th balloon"),
    since generated art can't reliably produce an exact count. The
    visual_description must describe BOTH the initial wide view of the
    challenge AND how the camera reveals the answer by the end of the same
    8-second clip (e.g. "the camera slowly pushes in on the balloon with the
    gold star as the reveal").
    Game theme: {brief}"""
    else:
        framing = f"""
    Break this into {num_scenes} scenes for a children's nursery-rhyme
    animation video in the style of Cocomelon.
    Song / theme: {brief}"""

    if previous_recap:
        if is_story:
            mode_note = "This part should be its own small chapter/adventure with a beginning, middle, and end that advances the overall story."
        elif is_game:
            mode_note = "Keep the same host character/mascot and visual world consistent with previous parts, but design brand new, different rounds -- do not reuse the same targets/decoys as before."
        else:
            mode_note = "Write a new song for this part, but staying consistent with the same characters and world as before."
        continuity_note = f"""

    IMPORTANT -- this is a continuation of an ongoing series, not a
    standalone video. Here is what happened in previous parts:
    {previous_recap}
    Continue naturally from exactly where it left off. Do not reintroduce
    the characters or setting from scratch, and do not repeat prior events.
    Keep the same character names, personalities, and setting as before.
    {mode_note}"""
        framing = framing.rstrip() + continuity_note

    has_custom_script = bool(script_chunks)

    if is_game_script:
        visual_instructions = """- visual_description: as specified above -- the SETUP/REVEAL/TAG moment
      matching this scene's role and context exactly, in the established
      cute 3D cartoon style. Be specific about colors/shapes so objects are
      clearly distinguishable, especially for near-identical decoys (e.g.
      differently-colored balls). ONE single continuous shot of ONE moment
      only -- never two shelves/rows, multiple panels, a grid, a collage,
      or a before/after comparison in the same image."""
    elif is_game:
        visual_instructions = f"""- visual_description: as specified above -- the wide view of the decoys
      plus target (optionally featuring {character_constraint} as a host/
      mascot pointing things out), AND the end-of-clip reveal camera move,
      in one description. Be specific and sensory about colors/shapes/
      patterns so the target is genuinely distinguishable."""
    else:
        script_match_clause = (
            """ CRITICAL: this scene's visual_description MUST depict the
      specific action(s) and object(s) that THIS SCENE'S narration_script
      segment (below) describes or implies -- if the lyric/line mentions a
      specific action or object (e.g. "hopping through the meadow", "knock
      on the door", "three little ducks"), the characters must visibly be
      doing/showing exactly that in this scene, not something generic or
      unrelated to those words. HOWEVER, keep depicting it as happening
      within the SAME one overall setting/backdrop established for this
      whole video (see the setting-consistency instruction below) -- e.g.
      if the lyric mentions "the meadow" and the established setting is a
      backyard, show the action happening in a grassy/meadow-like part of
      that SAME backyard, don't cut to a different, unrelated location
      just because a new word appears in the lyric. If this scene's
      narration_script segment contains more than one distinct idea or
      action (e.g. it covers two lines of the song), pick ONE single clear
      moment to depict -- the most visually vivid one -- rather than
      trying to fit every mentioned action into the shot. This must
      always be ONE single continuous scene: never split the image into
      multiple panels, a collage, a grid, or a before/after comparison."""
            if has_custom_script else ""
        )
        visual_instructions = f"""- visual_description: describe a cute, colorful 3D cartoon scene with
      {character_constraint} doing a simple, wholesome action. Be specific and
      sensory: name concrete objects, colors, textures, and physical actions
      rather than generic phrasing (e.g. "a fuzzy yellow duckling splashes
      bubbles onto a blue rubber boat" rather than "a duck plays in water").{script_match_clause}"""

    setting_consistency_note = (
        """

    SETTING CONSISTENCY: Before writing scene 1, decide on ONE specific,
    detailed setting/backdrop for this ENTIRE video (e.g. "a cozy pastel
    nursery with a rainbow rug, a big round window, and a toy shelf" --
    not vague like "a room"). Every single scene's visual_description
    must describe THAT SAME place -- same room/location, same key props,
    same overall look -- not a new or different-sounding backdrop each
    scene. Only the characters' pose/action (and, for a custom script,
    what the lyric/line specifically calls out within that place) should
    change from scene to scene, not the location itself -- unless the
    brief/story explicitly describes moving somewhere new (e.g. "then
    they went to the park"), in which case change it only at that point,
    not scene by scene."""
        if not is_game and not is_game_script else ""
    )

    prompt = f"""
    {framing.strip()}{setting_consistency_note}
    VOICE STYLE INSTRUCTIONS:
    {voice_profile}
    For each scene, return a JSON array where each element has:
    {visual_instructions}
    {script_instructions}
    - camera_motion: one of [slow_left_to_right, slow_zoom_in, slow_zoom_out,
      static, gentle_pan_up, gentle_pan_down, slow_dolly_in, tracking_shot,
      push_in_on_character, wide_to_close_up]{" -- prefer static/wide_to_close_up for a SETUP scene, and slow_zoom_in/push_in_on_character for a REVEAL scene, to visually land on the reveal" if is_game_script else ""}
    - sound_design: 1-2 short phrases describing ambient sound/SFX that fit
      the scene (e.g. "gentle birdsong, soft splashing water" or "cheerful
      background music, light footsteps") -- do not include narration/lyrics
      here, only ambient sound and music mood
    Return ONLY the JSON array, no markdown. It must be strictly valid JSON:
    escape any double-quote character that appears inside a string value
    (e.g. she said \\"hi\\", not she said "hi"), and do not include literal
    newline characters inside a string value.
    """.strip()

    scenes = None
    last_error = None
    for json_attempt in range(1, 4):
        response = _with_backoff(
            client.models.generate_content, model=model, contents=prompt, on_status=on_status,
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        try:
            scenes = json.loads(text)
            break
        except json.JSONDecodeError as e:
            last_error = e
            if on_status:
                on_status(f"Scene planning returned malformed JSON ({e}) - retrying ({json_attempt}/3)...")
    if scenes is None:
        raise ValueError(f"Scene planning failed: model did not return valid JSON after 3 attempts ({last_error})")

    if script_chunks:
        # Guarantee every chunk survives with its own scene, regardless of
        # what the model returned -- this is the actual fix for narration
        # getting dropped/shortened, not just a hint the model might follow.
        if len(scenes) < len(script_chunks):
            scenes += [{} for _ in range(len(script_chunks) - len(scenes))]
        scenes = scenes[:len(script_chunks)]
        for scene, chunk in zip(scenes, script_chunks):
            if isinstance(chunk, dict):
                scene["narration_script"] = chunk["narration"]
                fallback_visual = f"{character_constraint}, in a {chunk.get('role', 'scene')} scene"
                if chunk.get("context"):
                    fallback_visual += f" matching: {chunk['context']}"
                scene.setdefault("visual_description", fallback_visual)
                scene.setdefault(
                    "camera_motion",
                    "push_in_on_character" if chunk.get("role") == "reveal" else "static",
                )
            else:
                scene["narration_script"] = chunk
                scene.setdefault("visual_description", f"{character_constraint}, in a scene matching: {chunk}")
                scene.setdefault("camera_motion", "static")
            scene.setdefault("sound_design", "cheerful background music")

    for scene in scenes:
        scene["voice_profile"] = voice_profile
        for key, val in scene.items():
            if isinstance(val, str):
                scene[key] = clean(val)
    return scenes


def extract_character_names(client, model: str, scene_plans: list, on_status=None) -> str:
    """Ask the model to list the distinct named characters (e.g. "Bunny",
    "Baby Elephant") that plan_scenes ended up writing into the story's
    visual_description text. character_constraint (the field used to seed
    the character reference image) is a separate, sometimes-generic field
    -- it may say only "friendly animal characters" without ever naming the
    specific cast the story actually settled on, so a reference image built
    from character_constraint alone can silently omit or substitute one of
    them. Returns a comma-separated name list, or "" if none found /
    on any failure (never raises -- this is a best-effort consistency aid,
    not required for the pipeline to function)."""
    combined = "\n".join(
        f"Scene {i + 1}: {s.get('visual_description', '')}"
        for i, s in enumerate(scene_plans)
    )
    if not combined.strip():
        return ""
    prompt = f"""
    Read these scene descriptions from a children's animated video and list
    ONLY the distinct named characters that physically appear and act in
    them (e.g. "Bunny", "Baby Elephant", "Duck") -- proper names of actual
    individual animals/people/creatures, never:
      - a generic term like "the campfire" or "the sky"
      - a theme, moral, feeling, or abstract concept the story is ABOUT,
        even if it's repeated often or capitalized -- e.g. if the story's
        message is "sharing makes your heart grow", do NOT list "Growing
        Heart" or "Sharing" as if they were characters; they are not
        something a character reference image could ever depict
    One name per line, no numbering, no other text. If no named characters
    appear, return nothing.

    {combined}
    """.strip()
    try:
        response = _with_backoff(
            client.models.generate_content, model=model, contents=prompt, on_status=on_status,
        )
        names = [clean(line) for line in response.text.strip().splitlines() if clean(line)]
        return ", ".join(dict.fromkeys(names))
    except Exception:
        return ""


# --------------------------------------------------------------------------
# Tool 2: generate_scene_image
# --------------------------------------------------------------------------

def generate_scene_image(client, image_model: str, style_prefix: str,
                          visual_description: str, scene_num: int, out_dir: str,
                          reference_image_path: str = None, aspect_ratio: str = "16:9",
                          character_constraint: str = None, on_status=None) -> str:
    """Generate a reference frame for a scene. Returns the saved file path.

    If `reference_image_path` is given (the first scene's image), it's passed
    in as a visual anchor so the same characters/art style carry across scenes
    instead of being reinvented from scratch each time.

    `character_constraint`, if given, is restated explicitly in every scene's
    prompt (not just scene 1's) -- the per-scene visual_description comes
    from an earlier LLM planning step that doesn't reliably re-describe the
    characters in every scene, so this is a second, independent anchor for
    identity on top of the reference image itself.
    """
    character_line = f" Characters in this scene: {clean(character_constraint)}." if character_constraint else ""
    no_text_line = (
        " Do not include any text, words, letters, name labels, captions, "
        "nametags, or writing of any kind anywhere in the image -- no "
        "character names under/beside them, no on-screen text, nothing "
        "written at all, just the pure illustration."
    )
    framing_line = (
        " This is a VERTICAL 9:16 frame (tall, not wide) for a phone screen "
        "-- compose the scene to fill that vertical space: subjects large "
        "and close, occupying the frame top-to-bottom (e.g. stacked or "
        "vertically arranged elements, a closer camera distance), not a "
        "wide/landscape composition with large empty areas of plain "
        "background above or below it."
        if aspect_ratio == "9:16" else ""
    )

    contents = []
    if reference_image_path:
        with open(reference_image_path, "rb") as f:
            ref_bytes = f.read()
        contents.append(genai_types.Part.from_bytes(data=ref_bytes, mime_type="image/png"))
        contents.append(
            "CRITICAL: any character that already appears in the reference "
            "image above MUST look exactly the same in this new image -- "
            "identical character design, identical proportions, identical "
            "exact colors (fur/skin/hair, clothing, accessories), identical "
            "facial features and accessories, and the exact same overall "
            "art style and rendering (same line weight, same shading, same "
            "level of detail). Do not redesign, restyle, recolor, or "
            "reinterpret those characters. The BACKGROUND/SETTING, "
            "lighting, and camera framing from the reference image must "
            "ALSO carry over unchanged by default -- most scenes in the "
            "same video happen in the same place, so keep the same room/ "
            "location, same props/background elements, same lighting mood, "
            "and same camera distance/angle as the reference UNLESS the "
            "new scene's description below explicitly describes a "
            "different location or a clear scene change -- only then "
            "should the setting change to match it; otherwise only the "
            "characters' pose and action should differ from the "
            "reference. The reference image is not an exhaustive cast "
            "list: if the new scene below names a character that is NOT "
            "visible in the reference image, draw that character fresh, "
            "in the same art style as the reference, alongside the "
            "others -- never omit or refuse a character just because it "
            "wasn't in the reference." +
            character_line +
            framing_line +
            no_text_line +
            "\n\nNew scene: " + style_prefix + clean(visual_description)
        )
    else:
        contents.append(style_prefix + clean(visual_description) + character_line + framing_line + no_text_line)

    response = _with_backoff(
        client.models.generate_content,
        model=image_model,
        contents=contents,
        config=GenerateContentConfig(
            response_modalities=["IMAGE", "TEXT"],
            image_config=ImageConfig(aspect_ratio=aspect_ratio),
        ),
        on_status=on_status,
    )
    img = extract_image(response)
    if img is None:
        raise ValueError(
            f"No image returned by the model. Scene {scene_num} visual_description was: "
            f"{visual_description!r}. Response text: {getattr(response, 'text', None)!r}"
        )
    try:
        img.load()  # force full decode now, not lazily on first later use
    except Exception as e:
        raise ValueError(
            f"Model returned corrupted/incomplete image data for scene {scene_num}: {e}"
        )
    path = os.path.join(out_dir, f"scene_{scene_num}_ref.png")
    img.save(path)
    return path


# --------------------------------------------------------------------------
# Tool 3: generate_scene_video
# --------------------------------------------------------------------------

def _is_transient_veo_error(message) -> bool:
    """Detect Veo operation-level errors worth silently retrying (server
    overload/availability blips) rather than treating as a real generation
    failure -- these shouldn't consume the scene's limited retry budget or
    trigger a wasteful, costly re-generation of the reference image."""
    if not message:
        return False
    message = str(message).lower()
    return any(phrase in message for phrase in (
        "high load", "resource_exhausted", "try again later",
        "unavailable", "internal error", "deadline exceeded",
    ))


def generate_scene_video(client, video_model: str, image_path: str, prompt: str,
                          narration: str, voice_profile: str, scene_num: int,
                          out_dir: str, timeout: int = 300, on_status=None,
                          camera_motion: str = None, sound_design: str = None,
                          aspect_ratio: str = "16:9", cancel_check=None,
                          max_transient_retries: int = 3) -> str:
    """Animate a reference frame into an 8s video with narration. Returns file path.

    Transient Veo-side failures (server overload, "try again later",
    temporary unavailability) are retried internally here with backoff, up
    to max_transient_retries, resubmitting the exact same image/prompt --
    this is cheap and separate from the caller's scene-level retry budget,
    which is meant for real content issues (safety filters, bad prompts),
    not infrastructure blips.
    """
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    image_obj = genai_types.Image(image_bytes=image_bytes, mime_type="image/png")

    prompt_parts = [clean(prompt)]
    if camera_motion:
        prompt_parts.append(f"Camera: {clean(camera_motion.replace('_', ' '))}.")
    if sound_design:
        prompt_parts.append(f"Ambient sound and music: {clean(sound_design)}.")
    prompt_parts.append(
        f'Narration spoken in a {clean(voice_profile)}:\n"{clean(narration)}"'
    )
    full_prompt = "\n\n".join(prompt_parts)

    negative_prompt = (
        "blurry motion, distorted limbs, extra limbs, warped hands, text "
        "overlays, watermarks, logos, flickering artifacts, low quality"
    )

    transient_delay = 30
    for transient_attempt in range(1, max_transient_retries + 1):
        operation = _with_backoff(
            client.models.generate_videos,
            model=video_model,
            image=image_obj,
            prompt=full_prompt,
            config=GenerateVideosConfig(
                aspect_ratio=aspect_ratio,
                resolution="720p",
                number_of_videos=1,
                duration_seconds=8,
                generate_audio=True,
                negative_prompt=negative_prompt,
                person_generation="allow_adult",
            ),
            on_status=on_status,
        )

        start = time.time()
        while not operation.done:
            _check_cancel(cancel_check, f"scene {scene_num} video rendering")
            elapsed = int(time.time() - start)
            if elapsed > timeout:
                raise TimeoutError(f"Veo timed out after {timeout}s.")
            if on_status:
                on_status(f"Scene {scene_num}: rendering video... ({elapsed}s elapsed)")
            time.sleep(20)
            operation = _with_backoff(client.operations.get, operation, on_status=on_status)

        if not getattr(operation, "result", None):
            error = getattr(operation, "error", None)
            message = None
            if error:
                message = error.get("message") if isinstance(error, dict) else getattr(error, "message", error)
            if message and _is_transient_veo_error(message) and transient_attempt < max_transient_retries:
                if on_status:
                    on_status(
                        f"Scene {scene_num}: Veo is temporarily overloaded ({message}) - "
                        f"waiting {transient_delay}s and resubmitting the same clip "
                        f"(attempt {transient_attempt}/{max_transient_retries})..."
                    )
                _check_cancel(cancel_check, f"scene {scene_num} transient retry wait")
                time.sleep(transient_delay)
                transient_delay = min(transient_delay * 2, 120)
                continue
            if message:
                raise ValueError(
                    f"Video generation failed: {message}\n"
                    f"Scene {scene_num} visual_description was: {prompt!r}"
                )
            raise ValueError("Video generation failed: no result returned.")

        if not getattr(operation.result, "generated_videos", None):
            reasons = getattr(operation.result, "rai_media_filtered_reasons", None)
            if reasons:
                raise ValueError(
                    f"Video generation failed: filtered by safety settings - {'; '.join(reasons)}\n"
                    f"Scene {scene_num} visual_description was: {prompt!r}"
                )
            raise ValueError("Video generation failed: no videos in result.")

        video = operation.result.generated_videos[0]
        path = os.path.join(out_dir, f"scene_{scene_num}.mp4")
        with open(path, "wb") as f:
            f.write(video.video.video_bytes)
        return path

    raise ValueError(f"Video generation failed after {max_transient_retries} transient retries.")


# --------------------------------------------------------------------------
# Tool 4: evaluate_scene
# --------------------------------------------------------------------------

_AUDIO_SCORE_CRITERIA = ("narration_alignment", "narration_sync", "voice_profile")
_VISUAL_SCORE_CRITERIA = (
    "temporal_consistency", "motion_coherence", "prompt_adherence",
    "visual_quality", "scene_continuity",
)
_CRITICAL_SCORE = 2  # any single criterion at/below this fails the scene outright


def evaluate_scene(client, model: str, video_path: str, original_prompt: str,
                    narration_script: str = "", threshold: float = 3.0, on_status=None) -> dict:
    """Score a video clip on multiple criteria using Gemini. Returns a dict
    with scores/overall/pass/failure_type/feedback.

    "pass" and "failure_type" are computed here in Python from the raw
    per-criterion scores, never trusted from the model's own JSON. Simply
    averaging every criterion lets one badly-wrong one hide behind several
    good ones -- e.g. narration_alignment=1 (audio completely unrelated to
    the intended line) alongside six 5s for visual quality/prompt
    adherence/etc. averages to ~4.4, comfortably over a 3.0 threshold, so
    a clip with nonsense narration was passing untouched (observed in
    practice: exactly this scenario reached the final video). A critically
    bad score on any single audio or visual criterion now forces a fail
    regardless of the average, since excellent visuals don't make wrong
    narration acceptable.
    """
    from google.genai.types import Part

    with open(video_path, "rb") as f:
        video_bytes = f.read()
    video_part = Part.from_bytes(data=video_bytes, mime_type="video/mp4")

    if narration_script:
        narration_check = (
            "- narration_alignment: the spoken audio matches this expected narration:"
            f' "{narration_script}". Score 1 if the spoken words are completely'
            " different, incoherent, or unrecognizable -- this matters just as much"
            " as the visuals, a clip with wrong narration is not acceptable no"
            " matter how good it looks."
        )
    else:
        narration_check = "- narration_sync: audio pacing matches visual flow"

    eval_prompt = (
        "Watch this 8-second video clip carefully, actually listening to the "
        "spoken audio (not just the visuals).\n\n"
        f"It was generated from this prompt: {original_prompt}\n\n"
        "Score each criterion from 1 (poor) to 5 (excellent), independently --"
        " do not let a good score on one criterion soften a bad score on"
        " another:\n"
        "- temporal_consistency: objects coherent across frames\n"
        "- motion_coherence: camera matches prompt direction\n"
        "- prompt_adherence: visuals match scene description\n"
        "- visual_quality: sharp, no artifacts or distortion\n"
        f"{narration_check}\n"
        "- voice_profile: voice tone and pace match professional narration\n"
        "- scene_continuity: visual style is consistent\n\n"
        "Return ONLY a JSON object:\n"
        "{\n"
        '  "scores": {"criterion_name": score},\n'
        '  "feedback": "<what specifically is wrong, or \\"OK\\" if everything looks and sounds right>"\n'
        "}"
    )

    last_error = None
    for json_attempt in range(1, 4):
        response = _with_backoff(
            client.models.generate_content,
            model=model,
            contents=[video_part, eval_prompt],
            on_status=on_status,
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        try:
            parsed = json.loads(text)
            scores = parsed.get("scores") or {}
            if not scores:
                raise ValueError("response had no scores")
            overall = sum(scores.values()) / len(scores)

            failure_type = "none"
            for name in _AUDIO_SCORE_CRITERIA:
                if scores.get(name, 5) <= _CRITICAL_SCORE:
                    failure_type = "audio"
                    break
            if failure_type == "none":
                for name in _VISUAL_SCORE_CRITERIA:
                    if scores.get(name, 5) <= _CRITICAL_SCORE:
                        failure_type = "visual"
                        break
            passed = failure_type == "none" and overall >= threshold
            if not passed and failure_type == "none":
                # Below threshold on average without any single criterion
                # bad enough to pin down -- default to "visual" (forces a
                # full image+video regeneration, the safer fallback).
                failure_type = "visual"

            return {
                "scores": scores,
                "overall": overall,
                "pass": passed,
                "failure_type": failure_type,
                "feedback": parsed.get("feedback", "OK" if passed else ""),
            }
        except (json.JSONDecodeError, ValueError) as e:
            last_error = e
            if on_status:
                on_status(f"Quality scoring returned malformed JSON ({e}) - retrying ({json_attempt}/3)...")
    raise ValueError(f"Quality scoring failed: model did not return valid JSON after 3 attempts ({last_error})")


# --------------------------------------------------------------------------
# Final step: stitch scenes + optional watermark
# --------------------------------------------------------------------------

def _ffprobe_duration(path: str) -> float:
    return float(subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        check=True, capture_output=True, text=True,
    ).stdout.strip())


def stitch_and_watermark(scene_video_paths: list, out_dir: str, output_name: str,
                          watermark_text: str = "", aspect_ratio: str = "16:9",
                          on_status=None, crossfade_seconds: float = 0.5) -> str:
    """Concatenate scene videos with ffmpeg, optionally burn in a watermark.

    Scenes are re-encoded onto a uniform canvas (1280x720 for 16:9 landscape,
    720x1280 for 9:16 vertical/Shorts) before joining. Veo doesn't guarantee
    byte-identical resolution/SAR across separate generations, and a plain
    stream-copy concat (`-c copy`) preserves those per-clip mismatches, which
    shows up as pillarboxed/letterboxed segments partway through playback.
    Normalizing here avoids that.

    Consecutive scenes are joined with a short crossfade (video: xfade,
    audio: acrossfade) rather than a hard cut -- back-to-back 8s clips from
    independently-generated scenes otherwise produce a visibly abrupt jump
    (lighting/pose/background all snapping at once on the exact frame
    boundary), which reads as a jarring "scene change" rather than a
    continuous video. crossfade_seconds is capped per-pair to under half of
    the shorter of the two clips involved, so a short clip can't make the
    requested crossfade overlap more than the clip itself.
    """
    canvas_w, canvas_h = (720, 1280) if aspect_ratio == "9:16" else (1280, 720)

    n = len(scene_video_paths)
    inputs = []
    for p in scene_video_paths:
        inputs += ["-i", p]

    filter_parts = []
    for i in range(n):
        filter_parts.append(
            f"[{i}:v]scale={canvas_w}:{canvas_h}:force_original_aspect_ratio=decrease,"
            f"pad={canvas_w}:{canvas_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=25[v{i}];"
            f"[{i}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[a{i}];"
        )

    if n == 1:
        filter_parts.append("[v0]copy[outv];[a0]acopy[outa]")
    else:
        durations = [_ffprobe_duration(p) for p in scene_video_paths]
        cum_duration = durations[0]
        prev_v, prev_a = "v0", "a0"
        for i in range(1, n):
            d = max(0.1, min(crossfade_seconds, cum_duration - 0.1, durations[i] - 0.1))
            offset = max(0.0, cum_duration - d)
            out_v = f"vx{i}" if i < n - 1 else "outv"
            out_a = f"ax{i}" if i < n - 1 else "outa"
            filter_parts.append(
                f"[{prev_v}][v{i}]xfade=transition=fade:duration={d:.3f}:offset={offset:.3f}[{out_v}];"
                f"[{prev_a}][a{i}]acrossfade=d={d:.3f}[{out_a}]"
            )
            cum_duration = cum_duration + durations[i] - d
            prev_v, prev_a = out_v, out_a
            if i < n - 1:
                filter_parts[-1] += ";"
    filter_complex = "".join(filter_parts)

    if on_status:
        on_status(f"Joining {n} scenes into one video (re-encoding, can take a minute or two for longer videos)...")

    joined = os.path.join(out_dir, "_joined.mp4")
    subprocess.run(
        [FFMPEG, *inputs,
         "-filter_complex", filter_complex,
         "-map", "[outv]", "-map", "[outa]",
         "-c:v", "libx264", "-c:a", "aac",
         joined, "-y", "-loglevel", "error"],
        check=True,
    )

    output_path = os.path.join(out_dir, output_name)

    if watermark_text:
        if on_status:
            on_status("Adding watermark...")
        watermark_png = os.path.join(out_dir, "_watermark.png")
        _render_watermark_png(watermark_text, watermark_png, canvas_w)

        subprocess.run(
            [FFMPEG, "-i", joined, "-i", watermark_png,
             "-filter_complex", "overlay=W-w-30:H-h-30",
             "-c:a", "copy", output_path, "-y", "-loglevel", "error"],
            check=True,
        )
        os.remove(joined)
        os.remove(watermark_png)
    else:
        os.replace(joined, output_path)

    if on_status:
        on_status("Final video file written.")

    return output_path


def _render_watermark_png(text: str, out_path: str, canvas_w: int) -> None:
    """Render watermark text onto a transparent PNG with Pillow, sized to fit
    its text. Used instead of ffmpeg's `drawtext` filter, which requires an
    ffmpeg build with libfreetype -- not guaranteed to be present (e.g. the
    default Homebrew ffmpeg formula omits it)."""
    from PIL import Image, ImageDraw, ImageFont

    font_size = max(24, round(canvas_w * 32 / 1280))
    font = None
    for candidate in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if os.path.exists(candidate):
            font = ImageFont.truetype(candidate, font_size)
            break
    if font is None:
        font = ImageFont.load_default(size=font_size)

    pad = 10
    measure_img = Image.new("RGBA", (1, 1))
    bbox = ImageDraw.Draw(measure_img).textbbox((0, 0), text, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]

    img = Image.new("RGBA", (text_w + 2 * pad, text_h + 2 * pad), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [0, 0, img.width, img.height], radius=6, fill=(0, 0, 0, int(255 * 0.45))
    )
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(255, 255, 255, int(255 * 0.9)))
    img.save(out_path)


# --------------------------------------------------------------------------
# Full pipeline orchestration (used by the Streamlit app)
# --------------------------------------------------------------------------

def run_pipeline(config: dict, on_status=None, on_scene_image=None, on_scene_video=None,
                  on_scene_score=None, cancel_check=None):
    """
    Runs the whole plan -> image -> video -> evaluate -> retry -> stitch pipeline.

    config keys:
      project_id, location, text_model, image_model, video_model,
      brief, num_scenes, style_prefix, voice_profile, threshold,
      watermark_text, out_dir, output_name, max_retries, series_name

    Callbacks (all optional) let the UI show live progress:
      on_status(message)
      on_scene_image(scene_num, image_path)
      on_scene_video(scene_num, video_path)
      on_scene_score(scene_num, score_dict)

    `cancel_check`, if given, is a zero-arg callable returning True once the
    user has asked to stop. It's polled at safe points between API calls
    (never mid-request) and raises GenerationCancelled to unwind cleanly --
    the caller should catch that separately from other exceptions to show a
    "stopped" message instead of an error.

    Returns dict: {"scene_plans": [...], "final_video": path, "series_part_number": int|None}
    """
    os.makedirs(config["out_dir"], exist_ok=True)
    client = make_client(config["project_id"], config["location"])

    def status(msg):
        if on_status:
            on_status(msg)

    _check_cancel(cancel_check, "start")

    is_musical_song = config.get("content_type") == "MusicalSong"

    series_name = (config.get("series_name") or "").strip()
    series_dir = series_dir_for(series_name) if series_name else None
    series_state = load_series_state(series_dir) if series_dir else {"part_number": 0, "recap": None}

    if series_dir and series_state.get("recap"):
        status(f"Continuing series '{series_name}' from Part {series_state['part_number']}...")
    elif series_dir:
        status(f"Starting new series '{series_name}' (Part 1)...")

    script = config.get("script")
    script_chunks = None
    if script and script.strip():
        content_type = config.get("content_type")
        is_song_type = content_type in ("Song", "MusicalSong")
        # Song/MusicalSong scripts get packed denser (more words per 8s
        # scene) than the general default -- each scene is a real, costly
        # Veo clip, and sung lyric lines run short, so the conservative
        # default wastes whole scenes on 1-2 short lines. Packed tighter
        # here in exchange for a brisker (still singable) pace per clip.
        words_per_scene = SONG_WORDS_PER_SCENE if is_song_type else 18
        if content_type == "Game":
            script_chunks = parse_game_script(script)
        elif is_song_type:
            script_chunks = parse_annotated_song_script(script, words_per_scene=words_per_scene)
        if script_chunks and content_type == "Game":
            status(
                f"Script provided - understood as {len(script_chunks)} game scene(s) "
                f"(setup + reveal per round, from 'Round N:'/'Tag:' labels)."
            )
        elif script_chunks:
            status(
                f"Script provided - understood as {len(script_chunks)} scene(s), "
                f"recognizing chant/hook cues ('HOOK:', 'CALL & RESPONSE:', "
                f"'REPEATING ANCHOR:', etc.) and dropping any trailing "
                f"rationale/notes after the first Markdown heading."
            )
        else:
            script_chunks = split_script_into_scenes(script, words_per_scene=words_per_scene)
            status(f"Script provided ({len(script.split())} words) - sizing to {len(script_chunks)} scene(s) to fit it.")
        config["num_scenes"] = len(script_chunks)

    status("Planning scenes...")
    scene_plans = plan_scenes(
        client, config["text_model"], config["brief"],
        config["num_scenes"], config["voice_profile"],
        script_chunks, config.get("character_constraint"),
        config.get("narration_language", "English"),
        "Song" if is_musical_song else config.get("content_type", "Song"),
        previous_recap=series_state.get("recap"), on_status=status,
    )
    if len(scene_plans) != config["num_scenes"]:
        status(
            f"Note: model returned {len(scene_plans)} scenes, expected "
            f"{config['num_scenes']} - trimming to match."
        )
        scene_plans = scene_plans[:config["num_scenes"]]

    seed_reference_path = None
    if series_dir:
        existing_ref = os.path.join(series_dir, "character_ref.png")
        if os.path.exists(existing_ref):
            seed_reference_path = existing_ref

    final_video_paths = []
    character_ref_path = None

    character_constraint = config.get("character_constraint")
    if character_constraint:
        # character_constraint (the field used to seed the reference image)
        # is separate from -- and can be more generic than -- whatever
        # specific named characters plan_scenes actually invented while
        # writing the story (e.g. character_constraint says only "friendly
        # animal characters" while the story went on to write "Bunny",
        # "Duck", and "Baby Elephant" by name). Naming that actual cast
        # here, explicitly, is what lets the reference image and every
        # scene's prompt agree on who's supposed to be in the video.
        named_cast = extract_character_names(client, config["text_model"], scene_plans, on_status=status)
        if named_cast:
            cast_list = [n.strip() for n in named_cast.split(",") if n.strip()]
            numbered_cast = "; ".join(f"{i}) {n}" for i, n in enumerate(cast_list, 1))
            character_constraint = (
                f"{character_constraint} This story specifically features "
                f"exactly {len(cast_list)} named characters, who must ALL "
                f"appear in EVERY scene, each one individually and "
                f"distinctly recognizable: {numbered_cast}. Include exactly "
                f"ONE of each -- never merge two of them into one, never "
                f"substitute one for another, never silently drop one, and "
                f"never duplicate one (e.g. do not draw two giraffes or two "
                f"cats just to fill the frame -- if a character needs to "
                f"appear twice for the action, it's still the same one "
                f"individual, not a second copy)."
            )

    if not seed_reference_path and character_constraint:
        # Establish the FULL cast up front, in one dedicated image, instead
        # of letting whichever character(s) scene 1's own visual_description
        # happens to focus on become the de-facto "whole cast" for every
        # later scene -- otherwise a character who simply isn't in scene 1's
        # moment (e.g. a 3-character brief where scene 1 only shows 2 of
        # them) gets permanently locked out: later scenes that need them get
        # refused outright, since the reference is treated as an exhaustive
        # cast list, not just a style/identity anchor.
        status("Generating character reference sheet (establishes the full cast before any scene)...")
        try:
            character_ref_path = generate_scene_image(
                client, config["image_model"], config["style_prefix"],
                "A clean character reference sheet: ALL of the characters "
                "described below, standing together side by side, all "
                "clearly and fully visible, front-facing, in a plain, "
                "simple setting with neutral lighting -- this establishes "
                "what every character looks like before any scene is shot.",
                0, config["out_dir"], aspect_ratio=config.get("aspect_ratio", "16:9"),
                character_constraint=character_constraint, on_status=status,
            )
        except ValueError as e:
            status(f"Character reference sheet generation failed ({e}) - scene 1 will establish the look instead.")
            character_ref_path = None

    for i, scene in enumerate(scene_plans, start=1):
        attempt = 0
        image_path = None
        video_path = None
        score = None
        same_image_retry_used = False
        drop_reference_for_image = False

        while True:
            _check_cancel(cancel_check, f"scene {i}")
            attempt += 1
            if image_path is None:
                status(f"Scene {i}: generating reference image (attempt {attempt})...")
                reference_for_attempt = (
                    None if drop_reference_for_image
                    else (character_ref_path or seed_reference_path)
                )
                try:
                    image_path = generate_scene_image(
                        client, config["image_model"], config["style_prefix"],
                        scene["visual_description"], i, config["out_dir"],
                        reference_image_path=reference_for_attempt,
                        aspect_ratio=config.get("aspect_ratio", "16:9"),
                        character_constraint=character_constraint,
                        on_status=status,
                    )
                    if character_ref_path is None:
                        character_ref_path = image_path
                except ValueError as e:
                    if attempt > config.get("max_retries", 1):
                        raise
                    if reference_for_attempt and not drop_reference_for_image:
                        # A common failure here is the model refusing because
                        # it treats the reference image as an exhaustive cast
                        # list -- retrying with the exact same reference and
                        # prompt would just reproduce the same refusal, so
                        # drop the reference for this scene instead (costs a
                        # little scene-to-scene consistency, but produces a
                        # usable image instead of crashing the whole run).
                        drop_reference_for_image = True
                        status(
                            f"Scene {i}: image generation failed ({e}) - "
                            f"retrying WITHOUT the character reference image, "
                            f"in case a needed character wasn't in it..."
                        )
                    else:
                        status(f"Scene {i}: image generation failed ({e}) - retrying...")
                    continue
                if on_scene_image:
                    on_scene_image(i, image_path)

            status(f"Scene {i}: generating video (attempt {attempt})...")
            try:
                video_path = generate_scene_video(
                    client, config["video_model"], image_path,
                    scene["visual_description"], scene["narration_script"],
                    scene["voice_profile"], i, config["out_dir"],
                    on_status=status,
                    camera_motion=scene.get("camera_motion"),
                    sound_design=scene.get("sound_design"),
                    aspect_ratio=config.get("aspect_ratio", "16:9"),
                    cancel_check=cancel_check,
                )
            except ValueError as e:
                if attempt > config.get("max_retries", 1):
                    raise
                if not same_image_retry_used:
                    same_image_retry_used = True
                    status(f"Scene {i}: video generation failed ({e}) - retrying with the same image...")
                else:
                    status(f"Scene {i}: video generation failed again ({e}) - regenerating image too...")
                    image_path = None  # fall back to a fresh image + video
                    same_image_retry_used = False
                continue
            if on_scene_video:
                on_scene_video(i, video_path)

            status(f"Scene {i}: evaluating quality...")
            score = evaluate_scene(
                client, config["text_model"], video_path,
                scene["visual_description"], scene["narration_script"],
                config["threshold"], on_status=status,
            )
            if on_scene_score:
                on_scene_score(i, score)

            if score.get("pass") or attempt > config.get("max_retries", 1):
                break

            if score.get("failure_type") == "visual":
                image_path = None  # force regeneration of image + video

        final_video_paths.append(video_path)

    final_video = stitch_and_watermark(
        final_video_paths, config["out_dir"], config["output_name"],
        config.get("watermark_text", ""),
        aspect_ratio=config.get("aspect_ratio", "16:9"),
        on_status=status,
    )

    if is_musical_song:
        from lyria_music import generate_background_music, mix_background_music

        status("Generating instrumental background music...")
        try:
            music_prompt = (
                "Cheerful, warm instrumental music for a children's "
                "nursery-rhyme song. Simple, joyful melody with toddler-"
                "friendly instrumentation (glockenspiel, ukulele, light "
                "percussion), no vocals, seamlessly loopable. "
                f"Song theme: {config['brief']}"
            )
            music_path = generate_background_music(
                config["project_id"], config["location"], music_prompt,
                os.path.join(config["out_dir"], "_music.wav"),
            )
            status("Mixing music into the video...")
            mixed_path = os.path.join(config["out_dir"], "_with_music_" + config["output_name"])
            mix_background_music(final_video, music_path, mixed_path)
            os.replace(mixed_path, final_video)
            os.remove(music_path)
        except Exception as e:
            status(f"Could not add background music (keeping video without it): {e}")

    series_part_number = None
    if series_dir:
        status("Saving series continuity data for the next part (writing recap)...")
        os.makedirs(series_dir, exist_ok=True)
        if character_ref_path:
            shutil.copyfile(character_ref_path, os.path.join(series_dir, "character_ref.png"))
        recap = generate_recap(
            client, config["text_model"], scene_plans, series_state.get("recap"), on_status=status,
        )
        series_part_number = series_state.get("part_number", 0) + 1
        save_series_state(series_dir, series_part_number, recap)
        status(f"Saved as Part {series_part_number} of series '{series_name}'.")

    status("Done!")

    return {
        "scene_plans": scene_plans,
        "final_video": final_video,
        "series_part_number": series_part_number,
    }
