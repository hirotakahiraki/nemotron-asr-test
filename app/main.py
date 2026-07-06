from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.nemotron_asr import NemotronStreamingASR, StreamingASRSession


APP_ROOT = Path(__file__).resolve().parent
STATIC_ROOT = APP_ROOT / "static"

app = FastAPI(title="Nemotron 3.5 ASR Streaming")
app.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")

asr_service = NemotronStreamingASR()
realtime_sessions: dict[str, tuple[StreamingASRSession, Path]] = {}
realtime_sessions_lock = threading.Lock()


class AdvanceRequest(BaseModel):
    current_time: float


@app.on_event("startup")
def preload_model() -> None:
    asr_service.preload(target_lang="auto", strip_lang_tags=True)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_ROOT / "index.html")


@app.get("/offline")
def offline() -> FileResponse:
    return FileResponse(STATIC_ROOT / "offline.html")


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "ok": True,
        "model_name": asr_service.model_name,
        "att_context_size": asr_service.att_context_size,
        "chunk_seconds": asr_service.chunk_seconds,
        "model_loaded": asr_service.is_loaded,
        "realtime_sessions": len(realtime_sessions),
    }


@app.post("/api/transcribe")
async def transcribe(
    file: Annotated[UploadFile, File()],
    target_lang: Annotated[str, Form()] = "auto",
    strip_lang_tags: Annotated[bool, Form()] = True,
) -> dict[str, object]:
    suffix = validate_video_upload(file)

    with tempfile.TemporaryDirectory(prefix="nemotron-asr-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        video_path = tmp_path / f"input{suffix}"
        wav_path = tmp_path / "audio.wav"

        save_upload(file, video_path)
        extract_audio(video_path=video_path, wav_path=wav_path)
        try:
            transcript = asr_service.transcribe_file(
                wav_path=wav_path,
                target_lang=target_lang,
                strip_lang_tags=strip_lang_tags,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "text": transcript,
        "target_lang": target_lang,
        "strip_lang_tags": strip_lang_tags,
        "att_context_size": asr_service.att_context_size,
        "chunk_seconds": asr_service.chunk_seconds,
    }


@app.post("/api/realtime/session")
async def create_realtime_session(
    file: Annotated[UploadFile, File()],
    target_lang: Annotated[str, Form()] = "auto",
    strip_lang_tags: Annotated[bool, Form()] = True,
) -> dict[str, object]:
    suffix = validate_video_upload(file)
    session_id = uuid.uuid4().hex
    session_dir = Path(tempfile.mkdtemp(prefix=f"nemotron-realtime-{session_id}-"))
    video_path = session_dir / f"input{suffix}"
    wav_path = session_dir / "audio.wav"

    try:
        save_upload(file, video_path)
        extract_audio(video_path=video_path, wav_path=wav_path)
        session = asr_service.create_session(
            wav_path=wav_path,
            target_lang=target_lang,
            strip_lang_tags=strip_lang_tags,
        )
    except Exception as exc:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    with realtime_sessions_lock:
        realtime_sessions[session_id] = (session, session_dir)

    return {
        "session_id": session_id,
        "target_lang": target_lang,
        "strip_lang_tags": strip_lang_tags,
        "att_context_size": asr_service.att_context_size,
        "chunk_seconds": asr_service.chunk_seconds,
    }


@app.post("/api/realtime/session/{session_id}/advance")
def advance_realtime_session(session_id: str, payload: Annotated[AdvanceRequest, Body()]) -> dict[str, object]:
    session = get_realtime_session(session_id)
    try:
        return session.advance_to(payload.current_time)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/realtime/session/{session_id}")
def close_realtime_session_from_beacon(session_id: str) -> dict[str, object]:
    return delete_realtime_session(session_id)


@app.delete("/api/realtime/session/{session_id}")
def delete_realtime_session(session_id: str) -> dict[str, object]:
    with realtime_sessions_lock:
        entry = realtime_sessions.pop(session_id, None)
    if entry is None:
        return {"ok": True, "deleted": False}

    session, session_dir = entry
    session.close()
    shutil.rmtree(session_dir, ignore_errors=True)
    return {"ok": True, "deleted": True}


def get_realtime_session(session_id: str) -> StreamingASRSession:
    with realtime_sessions_lock:
        entry = realtime_sessions.get(session_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Realtime ASR session was not found.")
    return entry[0]


def validate_video_upload(file: UploadFile) -> str:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file was uploaded.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp4", ".m4v", ".mov", ".webm"}:
        raise HTTPException(status_code=400, detail="Upload an MP4/MOV/WebM video file.")
    return suffix


def save_upload(file: UploadFile, output_path: Path) -> None:
    with output_path.open("wb") as out_file:
        shutil.copyfileobj(file.file, out_file)


def extract_audio(video_path: Path, wav_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise HTTPException(
            status_code=500,
            detail="ffmpeg is not installed or is not available on PATH.",
        )

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        str(wav_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.strip() or "Could not extract audio from the uploaded video."
        raise HTTPException(status_code=400, detail=message) from exc
