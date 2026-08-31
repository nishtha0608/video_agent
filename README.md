# AI Video Agent — Streamlit App

A no-code frontend for the video-generation pipeline from your notebook.
Fill in a form, click **Generate Video**, watch progress live, download the result.

## 1. One-time setup (you already have this working, per your notebook)

- `gcloud auth application-default login` already run
- `ffmpeg` installed and on your PATH
- Python 3.10+

## 2. Install dependencies

```bash
cd video_agent_app
pip install -r requirements.txt
```

## 3. Run the app

```bash
streamlit run app.py
```

This opens a browser tab at `http://localhost:8501`.

## 4. Using it

**Sidebar (set once):**
- Google Cloud Project ID
- Vertex AI location (default `us-central1`)
- Model names (defaults match the notebook — usually no need to change)
- Quality threshold / retries

**Main form (change per video):**
- **What's the video about?** — your brief, e.g. "toy animals cleaning up a playroom"
- **Number of scenes**
- **Output file name**
- **Watermark text** (optional)
- Advanced: voice style / visual style text, if you want to tweak the look/sound

Click **🚀 Generate Video**. Each scene's reference image and clip appear live as
they're produced, along with a pass/fail quality score. When all scenes are done,
the final stitched (and optionally watermarked) video appears with a download button.

## Files

- `app.py` — the Streamlit UI (form + progress display)
- `pipeline.py` — the actual generation logic (planning, image gen, video gen,
  evaluation, stitching), ported directly from your notebook, callable without ADK
- `requirements.txt` — Python dependencies

## Notes

- This runs the same plan → image → video → evaluate → retry → stitch logic as the
  notebook, but as a plain function pipeline instead of an ADK agent — this makes
  progress easy to show in the UI and avoids extra ADK setup.
- Each scene takes a few minutes (mostly waiting on Veo). A 3-scene video takes
  roughly the same ~10 minutes as it did in the notebook.
- Videos are written to a temp folder (`ai_video_agent_run` under your OS temp dir)
  before being shown/downloaded.
