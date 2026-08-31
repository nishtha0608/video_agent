"""
Two-host podcast generation: a conversational script, synthesized as real
speech via Google Cloud Text-to-Speech (one voice per host), optionally
scored with a soft Lyria music bed, and packaged as a video for YouTube
upload -- either a single background image with a slow pan/zoom (default,
fast and cheap), or, when animation_mode="full", one Veo clip per dialogue
turn fitted to that turn's actual spoken length (same cost/time profile as
an equally-long scene-based video from pipeline.py).

By default this does NOT use Veo -- a multi-minute podcast would need
dozens of 8-second Veo clips to fill the runtime, which is slow and
expensive for content that's fundamentally audio, not animation. TTS
synthesizes the whole runtime directly instead. Full animation is opt-in
for when the extra cost/time is worth it. Either way this is its own
pipeline, not a mode of run_pipeline in pipeline.py.
"""

import base64
import json
import os
import re
import subprocess

import google.auth
import google.auth.transport.requests
import requests

from pipeline import (
    _check_cancel, _with_backoff, clean, make_client, generate_scene_image, generate_scene_video,
    FFMPEG, FFPROBE,
)
from lyria_music import generate_background_music, mix_audio_with_music

DEFAULT_HOST_A_VOICE = "en-US-Chirp3-HD-Achird"     # male
DEFAULT_HOST_B_VOICE = "en-US-Chirp3-HD-Achernar"   # female


# --------------------------------------------------------------------------
# Tool 1: plan_podcast_script
# --------------------------------------------------------------------------

def plan_podcast_script(client, model: str, brief: str, length_minutes: float,
                         host_a_name: str, host_b_name: str,
                         narration_language: str = "English", on_status=None) -> list:
    """Write a two-host podcast episode script with a real produced-show
    structure (cold open, intro, sub-topic segments, a recurring "fun fact"
    bit, sign-off) instead of one flat conversation. Returns a list of
    {"speaker": "A"|"B", "segment": str, "line": str} dialogue turns,
    roughly sized to fill length_minutes of natural spoken conversation
    (~140 words/minute)."""
    target_words = max(60, int(length_minutes * 140))
    prompt = f"""
    Write a two-host podcast episode script in {narration_language} between
    {host_a_name} and {host_b_name}, for a family-friendly kids' podcast.
    Topic: {brief}

    Structure it like a real produced show, not one flat conversation --
    use these segments IN ORDER (scale how many sub-topics you use to the
    target length below; for a very short episode, keep it to a cold open,
    one short discussion, and a sign-off, and skip the fun-fact bit):

    1. cold_open (1-2 lines): before any "welcome to the show" -- one host
       throws out an intriguing question, surprising fact, or funny moment
       related to the topic to hook the listener immediately.
    2. intro: hosts welcome listeners, briefly introduce themselves/the
       show, and introduce today's topic.
    3. topic (2-4 distinct sub-topics/angles on the theme -- more for a
       longer episode, fewer for a shorter one): each sub-topic should feel
       like its own mini-segment, not a continuous ramble. Hosts ask each
       other questions, react, playfully disagree, and add short stories
       or examples.
    4. fun_fact: one host says something like "ooh, time for our fun
       fact!" or "we got a question from a listener!" and shares a short
       surprising fact or answers a simple made-up listener question
       related to the topic.
    5. sign_off: hosts briefly recap what was fun/interesting about the
       episode, thank listeners for tuning in, and say a warm goodbye.

    Keep the tone playful, curious, and easy for a child to follow -- avoid
    long monologues, keep each turn short and conversational (like real
    people talking, not reading an essay aloud).

    Total spoken content should be approximately {target_words} words
    (about {length_minutes:.1f} minutes at a natural conversational pace).

    Return ONLY a JSON array where each element is:
    {{"speaker": "A" or "B", "segment": "cold_open" | "intro" | "topic" | "fun_fact" | "sign_off", "line": "<what they say -- one natural conversational turn>"}}
    "A" is always {host_a_name}, "B" is always {host_b_name}. No markdown, no preamble.
    It must be strictly valid JSON: escape any double-quote character that
    appears inside a string value (e.g. she said \\"hi\\", not she said
    "hi"), and do not include literal newline characters inside a string
    value.
    """.strip()

    turns = None
    last_error = None
    for json_attempt in range(1, 4):
        response = _with_backoff(
            client.models.generate_content, model=model, contents=prompt, on_status=on_status,
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        try:
            turns = json.loads(text)
            break
        except json.JSONDecodeError as e:
            last_error = e
            if on_status:
                on_status(f"Podcast script planning returned malformed JSON ({e}) - retrying ({json_attempt}/3)...")
    if turns is None:
        raise ValueError(f"Podcast script planning failed: model did not return valid JSON after 3 attempts ({last_error})")

    for turn in turns:
        turn["line"] = clean(turn["line"])
    return turns


def parse_podcast_script(script_text: str, host_a_name: str, host_b_name: str) -> list:
    """Parse a user-supplied script into dialogue turns instead of having the
    AI write one. Each non-empty line must start with a speaker label --
    "A:", "B:", the host's own name, just the core name if the full name
    has a trailing descriptor (handles "(...)", ", ...", and "... the ..."
    styles, e.g. "Dr. Paws (Dog Behavior Expert)" or "Bella the Bee
    Beekeeper" both match on just "Dr. Paws"/"Bella"), or just the first
    word of the name as a last resort -- or "Both:"/"Together:"/"All:" for
    a line they both say (turned into two consecutive turns, one per host,
    since they can't literally speak in one voice at once) -- followed by
    what they say, e.g.:
        Ollie: Hey everyone, welcome back!
        Mia: Today we're talking about something super cool.
        Both: Bye, everyone!
    Raises ValueError (with the offending line) if a line has no
    recognizable speaker label, so the caller can show an actionable error
    instead of silently misattributing dialogue."""
    def aliases(name: str) -> set:
        name = name.strip()
        variants = {name}
        variants.add(re.sub(r"\s*\([^)]*\)\s*$", "", name).strip())
        variants.add(name.split(",", 1)[0].strip())
        variants.add(re.split(r"\s+the\s+", name, maxsplit=1, flags=re.IGNORECASE)[0].strip())
        words = name.split()
        if words:
            variants.add(words[0].strip(".,"))
        return {v.lower() for v in variants if v}

    label_a = {"a"} | aliases(host_a_name)
    label_b = {"b"} | aliases(host_b_name)
    label_both = {"both", "together", "all"}

    turns = []
    for raw_line in script_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(
                f"Couldn't tell who's speaking in this line (missing 'Name:' prefix): {line!r}"
            )
        speaker_label, text = line.split(":", 1)
        speaker_label = speaker_label.strip().lower()
        text = text.strip()
        if not text:
            continue
        if speaker_label in label_a:
            turns.append({"speaker": "A", "line": clean(text)})
        elif speaker_label in label_b:
            turns.append({"speaker": "B", "line": clean(text)})
        elif speaker_label in label_both:
            turns.append({"speaker": "A", "line": clean(text)})
            turns.append({"speaker": "B", "line": clean(text)})
        else:
            raise ValueError(
                f"Unrecognized speaker {speaker_label!r} in line {line!r} -- "
                f"use '{host_a_name}:', '{host_b_name}:', 'A:', 'B:', or 'Both:'."
            )

    if not turns:
        raise ValueError("Custom script was provided but no valid dialogue lines were found.")
    return turns


# --------------------------------------------------------------------------
# Tool 2: synthesize_podcast_audio
# --------------------------------------------------------------------------

def _ffprobe_duration(path: str) -> float:
    return float(subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        check=True, capture_output=True, text=True,
    ).stdout.strip())


def _tts_synthesize(text: str, voice_name: str, language_code: str, project_id: str,
                     access_token: str, out_path: str) -> str:
    response = requests.post(
        "https://texttospeech.googleapis.com/v1/text:synthesize",
        headers={
            "Authorization": f"Bearer {access_token}",
            "X-Goog-User-Project": project_id,
            "Content-Type": "application/json",
        },
        json={
            "input": {"text": text},
            "voice": {"languageCode": language_code, "name": voice_name},
            "audioConfig": {"audioEncoding": "MP3"},
        },
        timeout=60,
    )
    if not response.ok:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError):
            message = response.text
        raise ValueError(f"Text-to-speech failed ({response.status_code}): {message}")
    audio_bytes = base64.b64decode(response.json()["audioContent"])
    with open(out_path, "wb") as f:
        f.write(audio_bytes)
    return out_path


SILENCE_GAP_SECONDS = 0.35


def synthesize_podcast_audio(script_turns: list, project_id: str, out_dir: str,
                              host_a_voice: str = DEFAULT_HOST_A_VOICE,
                              host_b_voice: str = DEFAULT_HOST_B_VOICE,
                              language_code: str = "en-US", on_status=None,
                              cancel_check=None):
    """Synthesize each turn with the right host's voice and concatenate them
    with brief pauses into one narration.mp3. Returns (narration_path,
    turn_durations) -- turn_durations (seconds, one per script_turns entry,
    NOT including the trailing silence gap) lets callers time-fit a visual
    to each turn, e.g. for per-turn animation."""
    creds, _ = google.auth.default()
    creds.refresh(google.auth.transport.requests.Request())

    silence_path = os.path.join(out_dir, "_podcast_silence.mp3")
    subprocess.run(
        [FFMPEG, "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", str(SILENCE_GAP_SECONDS),
         "-q:a", "9", silence_path, "-y", "-loglevel", "error"],
        check=True,
    )

    turn_paths = []
    turn_durations = []
    for i, turn in enumerate(script_turns):
        _check_cancel(cancel_check, f"podcast line {i + 1}")
        if on_status:
            on_status(f"Synthesizing line {i + 1}/{len(script_turns)}...")
        if not creds.valid:
            creds.refresh(google.auth.transport.requests.Request())
        voice = host_a_voice if turn["speaker"] == "A" else host_b_voice
        turn_path = os.path.join(out_dir, f"_podcast_turn_{i}.mp3")
        _tts_synthesize(turn["line"], voice, language_code, project_id, creds.token, turn_path)
        turn_paths.append(turn_path)
        turn_durations.append(_ffprobe_duration(turn_path))

    # Interleave turns with a short silence so back-and-forth doesn't sound rushed.
    sequence = []
    for i, p in enumerate(turn_paths):
        sequence.append(p)
        if i != len(turn_paths) - 1:
            sequence.append(silence_path)

    inputs = []
    for p in sequence:
        inputs += ["-i", p]
    filter_str = (
        "".join(f"[{i}:a]" for i in range(len(sequence)))
        + f"concat=n={len(sequence)}:v=0:a=1[aout]"
    )

    narration_path = os.path.join(out_dir, "_podcast_narration.mp3")
    subprocess.run(
        [FFMPEG, *inputs, "-filter_complex", filter_str, "-map", "[aout]",
         narration_path, "-y", "-loglevel", "error"],
        check=True,
    )

    for p in turn_paths:
        os.remove(p)
    os.remove(silence_path)
    return narration_path, turn_durations


# --------------------------------------------------------------------------
# Tool 3: make_podcast_video
# --------------------------------------------------------------------------

def make_podcast_video(image_path: str, audio_path: str, out_path: str,
                        aspect_ratio: str = "16:9") -> str:
    """Combine a single background image (with a slow Ken-Burns pan/zoom)
    and an audio track into a video, for YouTube upload. Much cheaper than
    per-scene Veo animation since there's only one generated image and no
    video model call at all."""
    canvas_w, canvas_h = (720, 1280) if aspect_ratio == "9:16" else (1280, 720)

    duration = _ffprobe_duration(audio_path)
    fps = 25
    total_frames = max(1, int(duration * fps))

    subprocess.run(
        [FFMPEG, "-loop", "1", "-i", image_path, "-i", audio_path,
         "-vf",
         f"scale={canvas_w * 2}:{canvas_h * 2},"
         f"zoompan=z='min(zoom+0.0006,1.15)':d={total_frames}:s={canvas_w}x{canvas_h}:fps={fps}",
         "-c:v", "libx264", "-c:a", "aac", "-shortest", "-pix_fmt", "yuv420p",
         out_path, "-y", "-loglevel", "error"],
        check=True,
    )
    return out_path


# --------------------------------------------------------------------------
# Tool 4: per-turn Veo animation ("Animate podcast visuals" mode)
# --------------------------------------------------------------------------

_CAMERA_MOTIONS = [
    "static", "slow_zoom_in", "gentle_pan_up", "tracking_shot",
    "push_in_on_character", "slow_left_to_right",
]


def build_studio_description(character_description: str, background_setting: str,
                              podcast_name: str) -> str:
    """Compose the full visual setting for the podcast set: the hosts plus a
    background/set description plus a signboard displaying the podcast's
    name, so every generated visual (static or animated) shares one
    consistent, branded backdrop instead of a generic, unlabeled room."""
    setting = clean(background_setting) if background_setting else (
        "a cozy, colorful kids' podcast studio with warm lighting, soft "
        "cushions, and playful decor"
    )
    board = (
        f' A wooden signboard or banner is clearly visible on the wall '
        f'behind them reading "{clean(podcast_name)}" in bold, friendly, '
        f'large, easy-to-read lettering.'
        if podcast_name else ""
    )
    return f"{clean(character_description)}, sitting together in {setting}.{board}"


def generate_podcast_visual_clips(client, video_model: str, image_model: str, style_prefix: str,
                                   character_description: str, studio_description: str,
                                   script_turns: list, host_a_name: str, host_b_name: str,
                                   out_dir: str, aspect_ratio: str = "16:9", on_status=None,
                                   cancel_check=None, max_retries: int = 2) -> list:
    """Generate one 8s Veo clip per dialogue turn, showing the hosts talking
    /reacting (using the same reference-image-carries-across-clips trick as
    the main video pipeline, for character consistency). Audio is Veo's own
    -- it's discarded later in favor of the real TTS narration, so it's used
    only to nudge natural-looking mouth movement/energy from the prompt.

    IMPORTANT limitation: Veo invents its own speech timing/mouth movement
    for each clip from the line text alone, independent of the real Google
    TTS audio that replaces it afterward -- the two will never match
    word-for-word, no matter how the prompt is written. The visual
    description below deliberately favors body language, gestures, and
    expression over tight mouth close-ups to keep any mismatch less
    noticeable, rather than promising exact lip-sync this architecture
    can't actually deliver.

    Each turn's visual_description also names that turn's actual spoken
    line so the shot reflects what's being discussed (a matching gesture,
    reaction, or small prop) instead of the same generic "sitting and
    talking" shot repeated for every turn.

    Retries image/video generation per turn (same pattern as run_pipeline's
    scene loop) instead of letting one bad response -- e.g. the image model
    occasionally responding with chatty text instead of an image -- crash
    the whole run and throw away every already-generated clip.

    This is the expensive, real-animation path: one Veo call per turn, same
    cost/time profile as an equally-long scene-based video."""
    reference_image_path = None
    clip_paths = []
    for i, turn in enumerate(script_turns):
        speaker_name = host_a_name if turn["speaker"] == "A" else host_b_name
        visual_description = (
            f"{studio_description} {speaker_name} is speaking with warm, "
            f"natural body language, gestures, and expressions -- avoid "
            f"tight close-ups on the mouth, since the exact words spoken in "
            f"this clip won't match the final narration audio. The other "
            f"host listens and reacts warmly. The scene should visually "
            f"reflect what {speaker_name} is currently saying: "
            f"\"{turn['line']}\" -- e.g. a gesture that illustrates it, an "
            f"expression matching its tone, or a small relevant prop or "
            f"visual detail, so this shot is distinct from the others, not "
            f"a generic sitting-and-talking repeat."
        )

        image_path = None
        clip_path = None
        attempt = 0
        same_image_retry_used = False
        while True:
            _check_cancel(cancel_check, f"podcast visual {i + 1}")
            attempt += 1
            if image_path is None:
                if on_status:
                    on_status(f"Generating podcast visual {i + 1}/{len(script_turns)} (reference image, attempt {attempt})...")
                try:
                    image_path = generate_scene_image(
                        client, image_model, style_prefix, visual_description, i + 1, out_dir,
                        reference_image_path=reference_image_path, aspect_ratio=aspect_ratio,
                        character_constraint=character_description, on_status=on_status,
                    )
                except ValueError as e:
                    if attempt > max_retries:
                        raise
                    if on_status:
                        on_status(f"Podcast visual {i + 1}: image generation failed ({e}) - retrying...")
                    continue

            if on_status:
                on_status(f"Generating podcast visual {i + 1}/{len(script_turns)} (animating, attempt {attempt})...")
            try:
                clip_path = generate_scene_video(
                    client, video_model, image_path, visual_description, turn["line"],
                    "warm, friendly podcast host voice", i + 1, out_dir,
                    on_status=on_status, camera_motion=_CAMERA_MOTIONS[i % len(_CAMERA_MOTIONS)],
                    aspect_ratio=aspect_ratio, cancel_check=cancel_check,
                )
                break
            except ValueError as e:
                if attempt > max_retries:
                    raise
                if not same_image_retry_used:
                    same_image_retry_used = True
                    if on_status:
                        on_status(f"Podcast visual {i + 1}: video generation failed ({e}) - retrying with the same image...")
                else:
                    if on_status:
                        on_status(f"Podcast visual {i + 1}: video generation failed again ({e}) - regenerating image too...")
                    image_path = None
                    same_image_retry_used = False
                continue

        if reference_image_path is None:
            reference_image_path = image_path
        clip_paths.append(clip_path)

    return clip_paths


def _fit_clip_to_duration(in_path: str, target_duration: float, out_path: str) -> str:
    """Trim or extend a Veo clip (dropping its audio) so its length exactly
    matches target_duration, without speeding up/slowing down playback
    (which would look unnatural) -- just cut it short to fit, or freeze on
    its last frame to fill extra time. Freezing (rather than looping the
    whole clip from the start) avoids a jarring repeated-talking-motion
    glitch, since the invented mouth movement already doesn't match the
    real narration audio -- visibly restarting it partway through would
    only make the mismatch more obvious, not less."""
    src_duration = _ffprobe_duration(in_path)
    if target_duration <= src_duration:
        subprocess.run(
            [FFMPEG, "-i", in_path, "-t", str(target_duration), "-an",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path, "-y", "-loglevel", "error"],
            check=True,
        )
    else:
        pad_seconds = target_duration - src_duration
        subprocess.run(
            [FFMPEG, "-i", in_path,
             "-vf", f"tpad=stop_mode=clone:stop_duration={pad_seconds}",
             "-t", str(target_duration), "-an",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path, "-y", "-loglevel", "error"],
            check=True,
        )
    return out_path


def assemble_animated_podcast_video(clip_paths: list, turn_durations: list, audio_path: str,
                                     out_path: str, out_dir: str, aspect_ratio: str = "16:9") -> str:
    """Fit each turn's Veo clip to that turn's actual spoken duration (plus
    the trailing silence gap, so the visual track stays in sync with the
    audio's pauses), concatenate them into one muted video track, then mux
    with the real narration audio. Returns out_path."""
    canvas_w, canvas_h = (720, 1280) if aspect_ratio == "9:16" else (1280, 720)

    fitted_paths = []
    for i, (clip_path, duration) in enumerate(zip(clip_paths, turn_durations)):
        target = duration + (SILENCE_GAP_SECONDS if i != len(clip_paths) - 1 else 0)
        fitted_path = os.path.join(out_dir, f"_podcast_fitted_{i}.mp4")
        _fit_clip_to_duration(clip_path, target, fitted_path)
        fitted_paths.append(fitted_path)

    filter_parts = []
    concat_inputs = ""
    for i in range(len(fitted_paths)):
        filter_parts.append(
            f"[{i}:v]scale={canvas_w}:{canvas_h}:force_original_aspect_ratio=decrease,"
            f"pad={canvas_w}:{canvas_h}:(ow-iw)/2:(oh-ih)/2,setsar=1[v{i}];"
        )
        concat_inputs += f"[v{i}]"
    filter_parts.append(f"{concat_inputs}concat=n={len(fitted_paths)}:v=1:a=0[outv]")
    filter_complex = "".join(filter_parts)

    inputs = []
    for p in fitted_paths:
        inputs += ["-i", p]
    inputs += ["-i", audio_path]

    subprocess.run(
        [FFMPEG, *inputs, "-filter_complex", filter_complex,
         "-map", "[outv]", "-map", f"{len(fitted_paths)}:a",
         "-c:v", "libx264", "-c:a", "aac", "-shortest", "-pix_fmt", "yuv420p",
         out_path, "-y", "-loglevel", "error"],
        check=True,
    )

    for p in fitted_paths:
        os.remove(p)
    return out_path


# --------------------------------------------------------------------------
# Full podcast pipeline orchestration
# --------------------------------------------------------------------------

def run_podcast_pipeline(config: dict, on_status=None, cancel_check=None) -> dict:
    """
    config keys:
      project_id, location, text_model, image_model, video_model, brief,
      length_minutes, host_a_name, host_b_name, host_a_voice, host_b_voice,
      narration_language, style_prefix, aspect_ratio, add_music (bool),
      out_dir, output_name,
      character_description (optional -- how the hosts look, for the
      background image/animation), background_setting (optional -- the
      studio/set backdrop, e.g. "a treehouse studio with fairy lights and
      leafy vines"; defaults to a generic cozy kids' podcast studio),
      podcast_name (optional -- shown on an in-scene signboard behind the
      hosts, e.g. "Fuzzy's Podcast"; defaults to "<Host A> & <Host B>'s
      Podcast"), script (optional -- your own dialogue instead of an
      AI-written one; see parse_podcast_script for the expected format),
      animation_mode ("static" (default) for one background image with a
      slow pan/zoom, or "full" for one Veo clip per dialogue turn -- real
      animation, but costs/takes roughly as long as an equally-long
      scene-based video; video_model is only used in "full")

    Returns: {"script_turns": [...], "final_video": path}
    """
    os.makedirs(config["out_dir"], exist_ok=True)
    client = make_client(config["project_id"], config["location"])

    def status(msg):
        if on_status:
            on_status(msg)

    _check_cancel(cancel_check, "start")

    custom_script = (config.get("script") or "").strip()
    if custom_script:
        status("Using your own script instead of writing one...")
        script_turns = parse_podcast_script(
            custom_script, config["host_a_name"], config["host_b_name"],
        )
    else:
        status("Writing podcast script...")
        script_turns = plan_podcast_script(
            client, config["text_model"], config["brief"], config["length_minutes"],
            config["host_a_name"], config["host_b_name"],
            config.get("narration_language", "English"), on_status=status,
        )

    _check_cancel(cancel_check, "after script")

    status(f"Synthesizing {len(script_turns)} lines of dialogue...")
    narration_path, turn_durations = synthesize_podcast_audio(
        script_turns, config["project_id"], config["out_dir"],
        config.get("host_a_voice", DEFAULT_HOST_A_VOICE),
        config.get("host_b_voice", DEFAULT_HOST_B_VOICE),
        config.get("narration_language_code", "en-US"),
        on_status=status, cancel_check=cancel_check,
    )

    _check_cancel(cancel_check, "after synthesis")

    audio_path = narration_path
    if config.get("add_music"):
        status("Generating background music bed...")
        try:
            music_prompt = (
                "Soft, warm, unobtrusive instrumental background music for a "
                "cozy kids' podcast. Gentle and calm so it never competes "
                "with spoken conversation, no vocals, seamlessly loopable. "
                f"Podcast topic: {config['brief']}"
            )
            music_path = generate_background_music(
                config["project_id"], config["location"], music_prompt,
                os.path.join(config["out_dir"], "_podcast_music.wav"),
            )
            status("Mixing music under the narration...")
            mixed_path = mix_audio_with_music(
                narration_path, music_path,
                os.path.join(config["out_dir"], "_podcast_mixed.mp3"),
            )
            audio_path = mixed_path
            os.remove(music_path)
        except Exception as e:
            status(f"Could not add background music (keeping plain narration): {e}")

    _check_cancel(cancel_check, "before visuals")

    character_description = (config.get("character_description") or "").strip()
    if not character_description:
        character_description = (
            f"Two friendly podcast host characters, {config['host_a_name']} "
            f"and {config['host_b_name']}"
        )
    podcast_name = (config.get("podcast_name") or "").strip() or (
        f"{config['host_a_name']} & {config['host_b_name']}'s Podcast"
    )
    studio_description = build_studio_description(
        character_description, config.get("background_setting"), podcast_name,
    )

    if config.get("animation_mode") == "full":
        status(f"Animating {len(script_turns)} podcast visuals (this takes a while, like a scene video)...")
        clip_paths = generate_podcast_visual_clips(
            client, config.get("video_model", "veo-3.1-fast-generate-001"),
            config["image_model"], config["style_prefix"], character_description,
            studio_description, script_turns, config["host_a_name"], config["host_b_name"],
            config["out_dir"], aspect_ratio=config.get("aspect_ratio", "16:9"), on_status=status,
            cancel_check=cancel_check,
        )
        status("Fitting animation to the conversation and assembling video...")
        final_video = assemble_animated_podcast_video(
            clip_paths, turn_durations, audio_path,
            os.path.join(config["out_dir"], config["output_name"]), config["out_dir"],
            aspect_ratio=config.get("aspect_ratio", "16:9"),
        )
    else:
        status("Generating podcast background image...")
        image_path = generate_scene_image(
            client, config["image_model"], config["style_prefix"],
            f"{studio_description} They are mid-conversation, chatting "
            f"warmly and smiling. Podcast topic: {config['brief']}",
            1, config["out_dir"], aspect_ratio=config.get("aspect_ratio", "16:9"),
            character_constraint=character_description,
            on_status=status,
        )
        status("Assembling video...")
        final_video = make_podcast_video(
            image_path, audio_path, os.path.join(config["out_dir"], config["output_name"]),
            aspect_ratio=config.get("aspect_ratio", "16:9"),
        )

    status("Done!")

    return {
        "script_turns": script_turns,
        "final_video": final_video,
    }
