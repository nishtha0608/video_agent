"""
Optional real instrumental background music via Lyria 2 on Vertex AI.

Separate from the core Gemini/Veo pipeline in pipeline.py -- uses the same
Google Cloud project/credentials already configured for that (no new API
key needed), but talks to Vertex AI's raw predict endpoint directly since
Lyria isn't exposed through the google-genai SDK's high-level client yet.
Both functions here are only called when a video explicitly asks for music,
and failures must never take down a video that otherwise generated fine.
"""

import base64
import os
import subprocess

import google.auth
import google.auth.transport.requests
import requests

from pipeline import FFMPEG, FFPROBE


def generate_background_music(project_id: str, location: str, prompt: str, out_path: str) -> str:
    """Generate ~30s of instrumental music via Lyria 2 and save it as a WAV
    file at out_path. Returns out_path."""
    creds, _ = google.auth.default()
    creds.refresh(google.auth.transport.requests.Request())

    url = (
        f"https://{location}-aiplatform.googleapis.com/v1/projects/{project_id}"
        f"/locations/{location}/publishers/google/models/lyria-002:predict"
    )
    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {creds.token}", "Content-Type": "application/json"},
        json={"instances": [{"prompt": prompt}], "parameters": {"sample_count": 1}},
        timeout=120,
    )
    response.raise_for_status()
    audio_b64 = response.json()["predictions"][0]["bytesBase64Encoded"]

    with open(out_path, "wb") as f:
        f.write(base64.b64decode(audio_b64))
    return out_path


def mix_background_music(video_path: str, music_path: str, out_path: str,
                          music_volume: float = 0.22) -> str:
    """Loop/trim `music_path` to match `video_path`'s duration and mix it in
    under the video's existing audio (narration + ambient), at reduced
    volume so the voice stays clearly audible. Writes to out_path."""
    duration = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", video_path],
        check=True, capture_output=True, text=True,
    ).stdout.strip()

    subprocess.run(
        [FFMPEG, "-i", video_path, "-i", music_path,
         "-filter_complex",
         f"[1:a]aloop=loop=-1:size=2000000000,atrim=0:{duration},volume={music_volume}[music];"
         f"[0:a][music]amix=inputs=2:duration=first:dropout_transition=2[aout]",
         "-map", "0:v", "-map", "[aout]",
         "-c:v", "copy", "-c:a", "aac", "-shortest",
         out_path, "-y", "-loglevel", "error"],
        check=True,
    )
    return out_path


def mix_audio_with_music(narration_path: str, music_path: str, out_path: str,
                          music_volume: float = 0.16) -> str:
    """Same idea as mix_background_music, but for a plain audio file (no
    video stream) -- used for podcast narration, which is mixed with music
    before being paired with a background image into a video."""
    duration = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", narration_path],
        check=True, capture_output=True, text=True,
    ).stdout.strip()

    subprocess.run(
        [FFMPEG, "-i", narration_path, "-i", music_path,
         "-filter_complex",
         f"[1:a]aloop=loop=-1:size=2000000000,atrim=0:{duration},volume={music_volume}[music];"
         f"[0:a][music]amix=inputs=2:duration=first:dropout_transition=2[aout]",
         "-map", "[aout]", "-c:a", "libmp3lame",
         out_path, "-y", "-loglevel", "error"],
        check=True,
    )
    return out_path
