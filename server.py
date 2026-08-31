"""
AI Video Agent - plain HTML/JS frontend
----------------------------------------
A minimal Flask server exposing pipeline.py over HTTP, paired with a plain
HTML page (templates/index.html) instead of Streamlit. Generation runs in a
background thread; the page polls /api/status for live progress.

Run with:  python3 server.py
Then open: http://localhost:5001
"""

import os
import shutil
import tempfile
import threading
import time
import traceback

from flask import Flask, jsonify, request, render_template, send_from_directory

from pipeline import run_pipeline, series_dir_for, load_series_state, GenerationCancelled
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

app = Flask(__name__)

OUT_DIR = os.path.join(tempfile.gettempdir(), "ai_video_agent_html_run")
os.makedirs(OUT_DIR, exist_ok=True)

AUTO_SAVE_DIR = "/Users/nishthaarora/Downloads/Youtube Folder"
os.makedirs(AUTO_SAVE_DIR, exist_ok=True)


def _auto_save(final_video_path, on_status=None):
    """Copy the finished video out of the temp working directory (which also
    holds every intermediate scene image/clip) into AUTO_SAVE_DIR -- only
    the final output, not the scene-by-scene artifacts, so the folder stays
    a clean, ready-to-upload library rather than filling up with temp files.
    Never lets a copy failure (e.g. permissions) fail an otherwise-successful
    generation."""
    try:
        dest = os.path.join(AUTO_SAVE_DIR, os.path.basename(final_video_path))
        shutil.copy2(final_video_path, dest)
        if on_status:
            on_status(f"Saved a copy to {dest}")
    except OSError as e:
        if on_status:
            on_status(f"Could not auto-save to {AUTO_SAVE_DIR} ({e}) - final video is still available above.")

_lock = threading.Lock()
_state = {
    "status": "idle", "messages": [], "scenes": {}, "final_video": None,
    "error": None, "series_part_number": None, "script_turns": None,
}
_cancel_event = threading.Event()


def _media_url(path):
    return f"/media/{os.path.basename(path)}?t={time.time()}"


def _reset_state():
    _cancel_event.clear()
    with _lock:
        _state["status"] = "running"
        _state["messages"] = []
        _state["scenes"] = {}
        _state["final_video"] = None
        _state["error"] = None
        _state["series_part_number"] = None
        _state["script_turns"] = None


def _run_job(config):
    def on_status(msg):
        with _lock:
            _state["messages"].append(msg)

    def on_scene_image(i, path):
        with _lock:
            _state["scenes"].setdefault(str(i), {})["image"] = _media_url(path)

    def on_scene_video(i, path):
        with _lock:
            _state["scenes"].setdefault(str(i), {})["video"] = _media_url(path)

    def on_scene_score(i, score):
        with _lock:
            _state["scenes"].setdefault(str(i), {})["score"] = score

    try:
        result = run_pipeline(
            config,
            on_status=on_status,
            on_scene_image=on_scene_image,
            on_scene_video=on_scene_video,
            on_scene_score=on_scene_score,
            cancel_check=_cancel_event.is_set,
        )
        _auto_save(result["final_video"], on_status=on_status)
        with _lock:
            _state["final_video"] = _media_url(result["final_video"])
            _state["series_part_number"] = result.get("series_part_number")
            _state["status"] = "done"
    except GenerationCancelled:
        with _lock:
            _state["messages"].append("Stopped by user.")
            _state["status"] = "cancelled"
    except Exception as e:
        with _lock:
            _state["error"] = f"{e}\n\n{traceback.format_exc()}"
            _state["status"] = "error"


def _run_podcast_job(config):
    def on_status(msg):
        with _lock:
            _state["messages"].append(msg)

    try:
        result = run_podcast_pipeline(config, on_status=on_status, cancel_check=_cancel_event.is_set)
        _auto_save(result["final_video"], on_status=on_status)
        with _lock:
            _state["final_video"] = _media_url(result["final_video"])
            _state["script_turns"] = result.get("script_turns")
            _state["status"] = "done"
    except GenerationCancelled:
        with _lock:
            _state["messages"].append("Stopped by user.")
            _state["status"] = "cancelled"
    except Exception as e:
        with _lock:
            _state["error"] = f"{e}\n\n{traceback.format_exc()}"
            _state["status"] = "error"


@app.route("/")
def index():
    return render_template(
        "index.html",
        default_voice_profile=DEFAULT_VOICE_PROFILE,
        default_voice_profile_story=DEFAULT_VOICE_PROFILE_STORY,
        default_voice_profile_game=DEFAULT_VOICE_PROFILE_GAME,
        default_style_prefix_animal=DEFAULT_STYLE_PREFIX_ANIMAL,
        default_style_prefix_human=DEFAULT_STYLE_PREFIX_HUMAN,
    )


@app.route("/api/generate", methods=["POST"])
def generate():
    with _lock:
        if _state["status"] in ("running", "cancelling"):
            return jsonify({"error": "A generation is already running."}), 409

    data = request.get_json(force=True)

    project_id = (data.get("project_id") or "").strip()
    brief = (data.get("brief") or "").strip()
    if not project_id:
        return jsonify({"error": "Google Cloud Project ID is required."}), 400
    if not brief:
        return jsonify({"error": "Please describe what the video is about."}), 400

    character_type = data.get("character_type", "Animal characters")
    character_prompt = (data.get("character_prompt") or "").strip()
    if character_prompt:
        character_constraint = character_prompt
        if character_type == "Human characters":
            character_constraint += (
                " -- these must be adults only (no children, babies, toddlers, "
                "or minors of any age)"
            )
    else:
        character_constraint = (
            CHARACTER_CONSTRAINT_HUMAN if character_type == "Human characters"
            else CHARACTER_CONSTRAINT_ANIMAL
        )

    config = {
        "project_id": project_id,
        "location": data.get("location") or "us-central1",
        "text_model": data.get("text_model") or "gemini-2.5-flash-lite",
        "image_model": data.get("image_model") or "gemini-2.5-flash-image",
        "video_model": data.get("video_model") or "veo-3.1-fast-generate-001",
        "brief": brief,
        "script": data.get("script") or "",
        "content_type": data.get("content_type") if data.get("content_type") in ("Story", "Game", "MusicalSong") else "Song",
        "series_name": (data.get("series_name") or "").strip(),
        "narration_language": data.get("narration_language") or "English",
        "character_constraint": character_constraint,
        "num_scenes": int(data.get("num_scenes") or 3),
        "aspect_ratio": "9:16" if data.get("aspect_ratio") == "9:16" else "16:9",
        "style_prefix": data.get("style_prefix") or DEFAULT_STYLE_PREFIX_ANIMAL,
        "voice_profile": data.get("voice_profile") or {
            "Story": DEFAULT_VOICE_PROFILE_STORY,
            "Game": DEFAULT_VOICE_PROFILE_GAME,
        }.get(data.get("content_type"), DEFAULT_VOICE_PROFILE),
        "threshold": float(data.get("threshold") or 3.0),
        "max_retries": int(data.get("max_retries") or 1),
        "watermark_text": data.get("watermark_text") or "",
        "out_dir": OUT_DIR,
        "output_name": data.get("output_name") or "final_video.mp4",
    }

    _reset_state()
    thread = threading.Thread(target=_run_job, args=(config,), daemon=True)
    thread.start()
    return jsonify({"started": True})


@app.route("/api/generate_podcast", methods=["POST"])
def generate_podcast():
    with _lock:
        if _state["status"] in ("running", "cancelling"):
            return jsonify({"error": "A generation is already running."}), 409

    data = request.get_json(force=True)

    project_id = (data.get("project_id") or "").strip()
    brief = (data.get("brief") or "").strip()
    if not project_id:
        return jsonify({"error": "Google Cloud Project ID is required."}), 400
    if not brief:
        return jsonify({"error": "Please describe what the podcast is about."}), 400

    config = {
        "project_id": project_id,
        "location": data.get("location") or "us-central1",
        "text_model": data.get("text_model") or "gemini-2.5-flash-lite",
        "image_model": data.get("image_model") or "gemini-2.5-flash-image",
        "video_model": data.get("video_model") or "veo-3.1-fast-generate-001",
        "brief": brief,
        "length_minutes": max(0.5, float(data.get("length_minutes") or 3)),
        "host_a_name": (data.get("host_a_name") or "Ollie").strip() or "Ollie",
        "host_b_name": (data.get("host_b_name") or "Mia").strip() or "Mia",
        "narration_language": data.get("narration_language") or "English",
        "style_prefix": data.get("style_prefix") or DEFAULT_STYLE_PREFIX_ANIMAL,
        "character_description": data.get("character_description") or "",
        "background_setting": data.get("background_setting") or "",
        "podcast_name": data.get("podcast_name") or "",
        "script": data.get("script") or "",
        "animation_mode": "full" if data.get("animation_mode") == "full" else "static",
        "aspect_ratio": "9:16" if data.get("aspect_ratio") == "9:16" else "16:9",
        "add_music": bool(data.get("add_music")),
        "out_dir": OUT_DIR,
        "output_name": data.get("output_name") or "podcast.mp4",
    }

    _reset_state()
    thread = threading.Thread(target=_run_podcast_job, args=(config,), daemon=True)
    thread.start()
    return jsonify({"started": True})


@app.route("/api/cancel", methods=["POST"])
def cancel():
    with _lock:
        if _state["status"] not in ("running", "cancelling"):
            return jsonify({"error": "No generation is running."}), 409
        _state["status"] = "cancelling"
        _state["messages"].append("Stopping... (may take up to ~20s to unwind safely)")
    _cancel_event.set()
    return jsonify({"stopping": True})


@app.route("/api/series_status")
def series_status():
    name = (request.args.get("name") or "").strip()
    if not name:
        return jsonify({"part_number": 0, "has_recap": False})
    state = load_series_state(series_dir_for(name))
    return jsonify({
        "part_number": state.get("part_number", 0),
        "has_recap": bool(state.get("recap")),
    })


@app.route("/api/status")
def status():
    with _lock:
        return jsonify(dict(_state))


@app.route("/media/<path:filename>")
def media(filename):
    return send_from_directory(OUT_DIR, filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
