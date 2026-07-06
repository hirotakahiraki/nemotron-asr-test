# Nemotron 3.5 ASR Streaming Demo

FastAPI app that accepts an MP4 upload, extracts mono 16 kHz WAV audio with `ffmpeg`, runs NVIDIA NeMo cache-aware streaming ASR with `nvidia/nemotron-3.5-asr-streaming-0.6b`, and returns the transcript to the browser.

The streaming configuration is fixed to:

```text
att_context_size = [56, 13]
chunk size = 14 frames = 14 * 80 ms = 1.12 s
```

## Prerequisites

- Linux
- Python >= 3.11
- `ffmpeg`
- CUDA GPU strongly recommended for this 0.6B model

Install system packages:

```bash
apt-get update && apt-get install -y ffmpeg libsndfile1
```

Install Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open:

```text
http://localhost:8000
```

The first transcription downloads and loads the Hugging Face model, so it can take a while.

## API

```bash
curl -F "file=@sample.mp4" \
  -F "target_lang=ja-JP" \
  -F "strip_lang_tags=true" \
  http://localhost:8000/api/transcribe
```

Use `target_lang=auto` for automatic language detection.
