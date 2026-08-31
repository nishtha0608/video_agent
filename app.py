"""
AI Video Agent - Streamlit frontend
------------------------------------
A simple form-based UI over the notebook's video-generation pipeline.
Run with:  streamlit run app.py
"""

import os
import tempfile
import traceback

import streamlit as st

from pipeline import (
    run_pipeline, series_dir_for, load_series_state, estimate_scenes_from_script,
    SONG_WORDS_PER_SCENE,
)
from podcast import run_podcast_pipeline
from character_presets import (
    DEFAULT_VOICE_PROFILE,
    DEFAULT_VOICE_PROFILE_STORY,
    DEFAULT_VOICE_PROFILE_GAME,
    DEFAULT_STYLE_PREFIX_ANIMAL,
    DEFAULT_STYLE_PREFIX_HUMAN,
    CHARACTER_CONSTRAINT_ANIMAL,
    CHARACTER_CONSTRAINT_HUMAN,
)

st.set_page_config(page_title="AI Video Agent", page_icon="🎬", layout="wide")

st.title("🎬 AI Video Agent")
st.caption("Fill in the fields below and click Generate — no code needed.")

# ---------------------------------------------------------------------------
# Sidebar: technical / project settings (set once, rarely changed)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Project settings")
    project_id = st.text_input("Google Cloud Project ID", value=os.environ.get("PROJECT_ID", ""))
    location = st.text_input("Vertex AI Location", value="us-central1")

    st.divider()
    st.subheader("Models")
    text_model = st.text_input("Text model", value="gemini-2.5-flash-lite")
    image_model = st.text_input("Image model", value="gemini-2.5-flash-image")
    video_model = st.text_input("Video model", value="veo-3.1-fast-generate-001")

    st.divider()
    st.subheader("Quality control")
    threshold = st.slider("Minimum quality score to pass (1-5)", 1.0, 5.0, 3.0, 0.5)
    _is_human_mode = st.session_state.get("character_type") == "Human characters"
    max_retries = st.slider(
        "Max retries per scene", 0, 5, 3 if _is_human_mode else 1,
        help=(
            "Human characters hit Veo's person/face safety filter more often "
            "than animal characters, somewhat inconsistently between "
            "generations, so they default to more retries. Animal characters "
            "rarely need retries, so they default lower to avoid paying for "
            "retries you don't need. Retries now reuse the same image before "
            "falling back to a fresh one, so extra attempts are cheaper than "
            "before."
        ),
    )

tab_video, tab_podcast = st.tabs(["🎬 Video Generator", "🎙️ Podcast"])

# ---------------------------------------------------------------------------
# Video Generator tab
# ---------------------------------------------------------------------------
with tab_video:
    col1, col2 = st.columns([2, 1])

    with col1:
        character_type = st.radio(
            "Character type",
            ["Animal characters", "Human characters"],
            horizontal=True,
            key="character_type",
            help=(
                "Human mode uses stylized middle-aged adult characters only. "
                "Veo's safety filter can never generate human child/baby/toddler "
                "faces, regardless of this setting — animal characters remain the "
                "safest choice for toddler-focused content."
            ),
        )

        content_type = st.radio(
            "Content type",
            [
                "Song (nursery rhyme)",
                "Story (spoken narration)",
                "Game (find it / spot it)",
                "Musical Song (real instrumental music)",
            ],
            horizontal=True,
            key="content_type",
            help=(
                "Song writes rhyming sing-along lyrics, like a Cocomelon-style "
                "nursery rhyme. Story writes spoken narration telling one "
                "continuous story with a beginning, middle, and end across the "
                "scenes, like a gentle animated bedtime story. Game writes "
                "self-contained 'spot it / find it' rounds (like 'Find the "
                "Balloon') -- each scene is its own round with a question and a "
                "reveal, not a continuing plot. Note: AI-generated art can't "
                "guarantee a perfectly fair/correct puzzle every round -- the "
                "quality check below will retry rounds that look unclear, but "
                "it's not a hard guarantee. Musical Song writes the same "
                "rhyming lyrics as Song, but also generates a real instrumental "
                "backing track (via Lyria on Vertex AI) and mixes it under the "
                "narration -- takes a bit longer and costs a bit more per video."
            ),
        )
        is_story_mode = content_type.startswith("Story")
        is_game_mode = content_type.startswith("Game")
        is_musical_song_mode = content_type.startswith("Musical Song")
        content_type_value = (
            "Story" if is_story_mode
            else "Game" if is_game_mode
            else "MusicalSong" if is_musical_song_mode
            else "Song"
        )

        series_name = st.text_input(
            "Series name (optional)",
            placeholder="e.g. Benny the Bunny's Adventures",
            help=(
                "Give your series a name to keep the same characters and continue "
                "the story across videos made on different days -- Part 1 today, "
                "Part 2 tomorrow, etc. Leave blank for a one-off video."
            ),
        )
        if series_name.strip():
            _series_state = load_series_state(series_dir_for(series_name.strip()))
            if _series_state.get("recap"):
                st.caption(
                    f"📚 Continuing **{series_name.strip()}** — this will be "
                    f"**Part {_series_state['part_number'] + 1}**, picking up "
                    f"from Part {_series_state['part_number']}."
                )
            else:
                st.caption(f"📚 Starting a new series: **{series_name.strip()}** — this will be **Part 1**.")

        if is_story_mode:
            brief_placeholder = (
                "e.g. A gentle bedtime story about a shy baby fox who's scared "
                "of the dark, until his forest friends show him the fireflies "
                "that light up the night, and he learns the dark isn't so "
                "scary after all."
            )
        elif is_game_mode:
            brief_placeholder = (
                "e.g. A cheerful bunny game-show host asks kids to find the "
                "balloon with a gold star among plain balloons, the duck with "
                "polka dots among plain ducks, and so on -- reveal each answer "
                "with a happy zoom-in."
            )
        else:
            brief_placeholder = (
                "e.g. A happy nursery rhyme about toy animal friends -- a bunny, "
                "a puppy, and a kitten -- working together to clean up their "
                "playroom after playtime, cheering each other on as they tidy "
                "up toys and books."
            )
        brief = st.text_area("What's the video about?", height=120, placeholder=brief_placeholder)

        narration_language = st.selectbox("Narration language", ["English", "Hindi"])

        script = st.text_area(
            "Your own script / lyrics (optional)",
            height=100,
            placeholder=(
                "Paste your own lyrics or narration here and it will be split "
                "across the scenes verbatim, instead of the AI inventing lyrics "
                "from the description above. Scene count is sized to your "
                "script automatically -- no need to set it below."
            ),
        )
        has_script = bool(script.strip())
        script_words_per_scene = SONG_WORDS_PER_SCENE if content_type_value in ("Song", "MusicalSong") else 18
        script_scene_estimate = estimate_scenes_from_script(script, words_per_scene=script_words_per_scene) if has_script else None

        default_style_prefix = (
            DEFAULT_STYLE_PREFIX_HUMAN if character_type == "Human characters"
            else DEFAULT_STYLE_PREFIX_ANIMAL
        )
        default_character_constraint = (
            CHARACTER_CONSTRAINT_HUMAN if character_type == "Human characters"
            else CHARACTER_CONSTRAINT_ANIMAL
        )

        default_voice_profile = {
            "Story": DEFAULT_VOICE_PROFILE_STORY,
            "Game": DEFAULT_VOICE_PROFILE_GAME,
        }.get(content_type_value, DEFAULT_VOICE_PROFILE)

        with st.expander("Advanced: voice & visual style (optional)"):
            voice_profile = st.text_area("Voice / narration style", value=default_voice_profile, height=100)
            character_prompt = st.text_area(
                "Character description (optional)",
                height=100,
                placeholder=(
                    "e.g. Benny, a light-blue bunny with floppy ears and a red "
                    "bowtie; Daisy, an orange kitten with a pink bow. Leave blank "
                    "to let the AI use generic characters instead."
                ),
                help="Describe specific, named characters to keep them consistent across scenes.",
            )
            style_prefix = st.text_area("Visual / animation style", value=default_style_prefix, height=100)

        if character_prompt.strip():
            character_constraint = character_prompt.strip()
            if character_type == "Human characters":
                character_constraint += (
                    " -- these must be adults only (no children, babies, toddlers, "
                    "or minors of any age)"
                )
        else:
            character_constraint = default_character_constraint

    with col2:
        video_format = st.radio(
            "Video format",
            ["Landscape (16:9)", "Vertical (9:16 — Shorts/Reels/TikTok)"],
            help="Vertical is what YouTube Shorts, Instagram Reels, and TikTok expect.",
        )
        aspect_ratio = "9:16" if video_format.startswith("Vertical") else "16:9"
        num_scenes = st.number_input(
            "Number of scenes", min_value=1, max_value=40,
            value=script_scene_estimate or 3, disabled=has_script,
            help="Each scene is 8 seconds. Stories often need more scenes than songs to fit a full beginning/middle/end.",
        )
        if has_script:
            st.caption(f"Ignored -- sized automatically to **{script_scene_estimate} scene(s)** from your script.")
        output_name = st.text_input("Output file name", value="final_video.mp4", key="video_output_name")
        watermark_text = st.text_input("Watermark text (leave blank for none)", value="")
        generate_clicked = st.button("🚀 Generate Video", type="primary", use_container_width=True)

    st.divider()

    if generate_clicked:
        if not project_id:
            st.error("Please enter your Google Cloud Project ID in the sidebar.")
        elif not brief.strip():
            st.error("Please describe what the video is about.")
        else:
            out_dir = os.path.join(tempfile.gettempdir(), "ai_video_agent_run")
            status_box = st.empty()
            scene_containers = {}

            def on_status(msg):
                status_box.info(msg)

            def on_scene_image(i, path):
                with scene_containers[i]:
                    st.image(path, caption=f"Scene {i} reference image", width=350)

            def on_scene_video(i, path):
                with scene_containers[i]:
                    st.video(path)

            def on_scene_score(i, score):
                with scene_containers[i]:
                    verdict = "✅ Passed" if score.get("pass") else "🔁 Retrying"
                    st.write(f"**Score:** {score.get('overall')} — {verdict}")
                    st.caption(score.get("feedback", ""))

            for i in range(1, num_scenes + 1):
                scene_containers[i] = st.container()
                with scene_containers[i]:
                    st.subheader(f"Scene {i}")

            try:
                config = {
                    "project_id": project_id,
                    "location": location,
                    "text_model": text_model,
                    "image_model": image_model,
                    "video_model": video_model,
                    "brief": brief,
                    "script": script,
                    "content_type": content_type_value,
                    "series_name": series_name,
                    "narration_language": narration_language,
                    "character_constraint": character_constraint,
                    "num_scenes": num_scenes,
                    "aspect_ratio": aspect_ratio,
                    "style_prefix": style_prefix,
                    "voice_profile": voice_profile,
                    "threshold": threshold,
                    "max_retries": max_retries,
                    "watermark_text": watermark_text,
                    "out_dir": out_dir,
                    "output_name": output_name,
                }
                result = run_pipeline(
                    config,
                    on_status=on_status,
                    on_scene_image=on_scene_image,
                    on_scene_video=on_scene_video,
                    on_scene_score=on_scene_score,
                )
                if result.get("series_part_number"):
                    status_box.success(
                        f"🎉 Final video is ready! Saved as Part {result['series_part_number']} "
                        f"of '{series_name.strip()}'."
                    )
                else:
                    status_box.success("🎉 Final video is ready!")
                st.subheader("Final video")
                st.video(result["final_video"])
                with open(result["final_video"], "rb") as f:
                    st.download_button(
                        "⬇️ Download final video",
                        f,
                        file_name=output_name,
                        mime="video/mp4",
                        use_container_width=True,
                    )
            except Exception as e:
                status_box.error(f"Something went wrong: {e}")
                st.code(traceback.format_exc())

# ---------------------------------------------------------------------------
# Podcast tab
# ---------------------------------------------------------------------------
with tab_podcast:
    st.caption(
        "No Veo animation here -- a multi-minute episode would need dozens of "
        "costly 8-second Veo clips to animate scene by scene. This pairs real "
        "two-host speech (Google Cloud TTS) with one background image and a "
        "slow pan/zoom instead -- faster, cheaper, and built for real length."
    )

    pod_col1, pod_col2 = st.columns([2, 1])

    with pod_col1:
        podcast_brief = st.text_area(
            "What's the podcast about?",
            height=120,
            placeholder=(
                "e.g. Two curious animal friends explore why the sky is blue, "
                "with fun facts and silly questions along the way."
            ),
        )
        pod_name_col1, pod_name_col2 = st.columns(2)
        with pod_name_col1:
            host_a_name = st.text_input("Host A name", value="Ollie")
        with pod_name_col2:
            host_b_name = st.text_input("Host B name", value="Mia")

        podcast_language = st.selectbox("Narration language", ["English", "Hindi"], key="podcast_language")

        with st.expander("Advanced: hosts' look, set & your own script (optional)"):
            podcast_character_description = st.text_area(
                "Host character description (optional)",
                height=100,
                placeholder=(
                    "e.g. Ollie, a fuzzy orange fox with round glasses and a "
                    "blue bowtie; Mia, a fluffy white rabbit with pink ears "
                    "and a polka-dot headband. Leave blank for generic host "
                    "characters."
                ),
                help="Describes how the two hosts look in the background image -- doesn't affect their voices.",
            )
            podcast_name = st.text_input(
                "Podcast name (optional)",
                placeholder="e.g. Fuzzy's Podcast",
                help=(
                    "Shown on a signboard/banner behind the hosts in every "
                    "generated visual. Leave blank to default to \"<Host A> "
                    "& <Host B>'s Podcast\". AI-rendered text on a backdrop "
                    "can occasionally come out slightly garbled -- an "
                    "inherent image-model limitation, not guaranteed perfect."
                ),
            )
            podcast_background_setting = st.text_area(
                "Background / set description (optional)",
                height=80,
                placeholder=(
                    "e.g. a treehouse studio with fairy lights and leafy "
                    "vines poking in through the window. Leave blank for a "
                    "generic cozy kids' podcast studio."
                ),
                help="Describes the studio/set the hosts sit in, separate from how the hosts themselves look.",
            )
            podcast_script = st.text_area(
                "Your own script / dialogue (optional)",
                height=150,
                placeholder=(
                    "Paste your own conversation instead of letting the AI "
                    "write one. One line per turn, prefixed with the "
                    "speaker's name (or A:/B:), e.g.:\n"
                    "Ollie: Hey everyone, welcome back!\n"
                    "Mia: Today we're talking about something super fun."
                ),
            )
        has_podcast_script = bool(podcast_script.strip())

    with pod_col2:
        length_minutes = st.number_input(
            "Podcast length (minutes)", min_value=0.5, max_value=10.0, value=3.0, step=0.5,
            disabled=has_podcast_script,
            help="A two-host conversation is written and synthesized to roughly fill this length.",
        )
        if has_podcast_script:
            st.caption("Ignored -- the episode is exactly as long as your script.")
        podcast_format = st.radio(
            "Video format",
            ["Landscape (16:9)", "Vertical (9:16 — Shorts/Reels/TikTok)"],
            key="podcast_format",
        )
        podcast_aspect_ratio = "9:16" if podcast_format.startswith("Vertical") else "16:9"
        add_music = st.checkbox(
            "Add soft background music (via Lyria on Vertex AI)",
            help="Generates a real instrumental bed and mixes it quietly under the conversation. Adds time and cost per episode.",
        )
        animate_podcast = st.checkbox(
            "Animate podcast visuals (like the rhymes)",
            help=(
                "Instead of one still image with a slow pan/zoom, generates a "
                "real Veo-animated clip for every dialogue turn, fitted to "
                "that turn's actual spoken length. Real motion, but costs and "
                "takes roughly as long as an equally-long scene-based video "
                "(one Veo clip per turn) -- off by default to keep episodes "
                "fast and cheap."
            ),
        )
        podcast_output_name = st.text_input("Output file name", value="podcast.mp4", key="podcast_output_name")
        generate_podcast_clicked = st.button(
            "🎙️ Generate Podcast", type="primary", use_container_width=True,
        )

    st.divider()

    if generate_podcast_clicked:
        if not project_id:
            st.error("Please enter your Google Cloud Project ID in the sidebar.")
        elif not podcast_brief.strip():
            st.error("Please describe what the podcast is about.")
        else:
            podcast_out_dir = os.path.join(tempfile.gettempdir(), "ai_video_agent_podcast_run")
            podcast_status_box = st.empty()

            def on_podcast_status(msg):
                podcast_status_box.info(msg)

            try:
                podcast_config = {
                    "project_id": project_id,
                    "location": location,
                    "text_model": text_model,
                    "image_model": image_model,
                    "video_model": video_model,
                    "brief": podcast_brief,
                    "length_minutes": length_minutes,
                    "host_a_name": host_a_name.strip() or "Ollie",
                    "host_b_name": host_b_name.strip() or "Mia",
                    "narration_language": podcast_language,
                    "style_prefix": DEFAULT_STYLE_PREFIX_ANIMAL,
                    "character_description": podcast_character_description,
                    "podcast_name": podcast_name,
                    "background_setting": podcast_background_setting,
                    "script": podcast_script,
                    "animation_mode": "full" if animate_podcast else "static",
                    "aspect_ratio": podcast_aspect_ratio,
                    "add_music": add_music,
                    "out_dir": podcast_out_dir,
                    "output_name": podcast_output_name,
                }
                podcast_result = run_podcast_pipeline(podcast_config, on_status=on_podcast_status)

                podcast_status_box.success("🎉 Podcast is ready!")
                st.subheader("Final podcast video")
                st.video(podcast_result["final_video"])
                with open(podcast_result["final_video"], "rb") as f:
                    st.download_button(
                        "⬇️ Download podcast",
                        f,
                        file_name=podcast_output_name,
                        mime="video/mp4",
                        use_container_width=True,
                        key="podcast_download",
                    )

                SEGMENT_LABELS = {
                    "cold_open": "🎬 Cold open", "intro": "👋 Intro",
                    "topic": "💬 Discussion", "fun_fact": "✨ Fun fact",
                    "sign_off": "👋 Sign-off",
                }
                with st.expander("Full script"):
                    last_segment = None
                    for turn in podcast_result["script_turns"]:
                        segment = turn.get("segment")
                        if segment and segment != last_segment:
                            st.caption(SEGMENT_LABELS.get(segment, segment.replace("_", " ").title()))
                            last_segment = segment
                        speaker_name = host_a_name if turn["speaker"] == "A" else host_b_name
                        st.markdown(f"**{speaker_name}:** {turn['line']}")
            except Exception as e:
                podcast_status_box.error(f"Something went wrong: {e}")
                st.code(traceback.format_exc())
