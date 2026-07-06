from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

import torch


class StreamingASRSession:
    def __init__(
        self,
        service: "NemotronStreamingASR",
        wav_path: Path,
        target_lang: str = "auto",
        strip_lang_tags: bool = True,
    ) -> None:
        self.service = service
        self.wav_path = wav_path
        self.target_lang = target_lang or "auto"
        self.strip_lang_tags = strip_lang_tags
        self.lock = threading.Lock()
        self.done = False
        self.step_num = 0
        self.processed_seconds = 0.0
        self.text = ""
        self._previous_hypotheses = None
        self._pred_out_stream = None

        self.model = service._load_model(target_lang=self.target_lang, strip_lang_tags=self.strip_lang_tags)
        with service._infer_lock:
            service._configure_prompt(self.model, self.target_lang, self.strip_lang_tags)
            self.streaming_buffer = service._make_streaming_buffer(self.model)
            self.streaming_buffer.append_audio_file(str(wav_path), stream_id=-1)
            batch_size = len(self.streaming_buffer.streams_length)
            (
                self._cache_last_channel,
                self._cache_last_time,
                self._cache_last_channel_len,
            ) = self.model.encoder.get_initial_cache_state(batch_size=batch_size)
            self._iterator = iter(self.streaming_buffer)

    def advance_to(self, target_seconds: float) -> dict[str, Any]:
        target_seconds = max(0.0, target_seconds)
        with self.lock:
            with self.service._infer_lock:
                self.service._configure_prompt(self.model, self.target_lang, self.strip_lang_tags)
                while not self.done and self.processed_seconds + 1e-6 < target_seconds:
                    try:
                        chunk_audio, chunk_lengths = next(self._iterator)
                    except StopIteration:
                        self.done = True
                        break

                    chunk_audio = chunk_audio.to(device=self.service._device, dtype=self.service._compute_dtype)
                    chunk_lengths = chunk_lengths.to(device=self.service._device)
                    with torch.inference_mode():
                        (
                            self._pred_out_stream,
                            transcribed_texts,
                            self._cache_last_channel,
                            self._cache_last_time,
                            self._cache_last_channel_len,
                            self._previous_hypotheses,
                        ) = self.model.conformer_stream_step(
                            processed_signal=chunk_audio,
                            processed_signal_length=chunk_lengths,
                            cache_last_channel=self._cache_last_channel,
                            cache_last_time=self._cache_last_time,
                            cache_last_channel_len=self._cache_last_channel_len,
                            keep_all_outputs=self.streaming_buffer.is_buffer_empty(),
                            previous_hypotheses=self._previous_hypotheses,
                            previous_pred_out=self._pred_out_stream,
                            drop_extra_pre_encoded=self.service._drop_extra_pre_encoded(self.model, self.step_num),
                            return_transcription=True,
                        )
                    texts = self.service._extract_text(transcribed_texts)
                    if texts:
                        self.text = texts[0]
                        if self.strip_lang_tags:
                            self.text = self.service._strip_lang_tag(self.text)
                    self.step_num += 1
                    self.processed_seconds = self.step_num * self.service.chunk_seconds

        return {
            "text": self.text,
            "processed_seconds": self.processed_seconds,
            "target_seconds": target_seconds,
            "done": self.done,
            "chunk_seconds": self.service.chunk_seconds,
        }

    def close(self) -> None:
        with self.lock:
            if hasattr(self, "streaming_buffer"):
                self.streaming_buffer.reset_buffer()


class NemotronStreamingASR:
    model_name = "nvidia/nemotron-3.5-asr-streaming-0.6b"
    att_context_size = [56, 13]
    chunk_seconds = 14 * 0.08

    def __init__(self, cuda: int | None = None) -> None:
        self.cuda = cuda
        self._model = None
        self._device = None
        self._compute_dtype = torch.float32
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def transcribe_file(self, wav_path: Path, target_lang: str = "auto", strip_lang_tags: bool = True) -> str:
        model = self._load_model(target_lang=target_lang, strip_lang_tags=strip_lang_tags)

        with self._infer_lock:
            self._configure_prompt(model, target_lang, strip_lang_tags)
            streaming_buffer = self._make_streaming_buffer(model)
            streaming_buffer.append_audio_file(str(wav_path), stream_id=-1)
            try:
                transcripts = self._perform_streaming(model, streaming_buffer)
            finally:
                streaming_buffer.reset_buffer()

        text = transcripts[0] if transcripts else ""
        if strip_lang_tags:
            text = self._strip_lang_tag(text)
        return text

    def preload(self, target_lang: str = "auto", strip_lang_tags: bool = True) -> None:
        self._load_model(target_lang=target_lang, strip_lang_tags=strip_lang_tags)

    def create_session(self, wav_path: Path, target_lang: str = "auto", strip_lang_tags: bool = True) -> StreamingASRSession:
        return StreamingASRSession(
            service=self,
            wav_path=wav_path,
            target_lang=target_lang,
            strip_lang_tags=strip_lang_tags,
        )

    @staticmethod
    def _strip_lang_tag(text: str) -> str:
        return re.sub(r"\s*<[a-z]{2}-[A-Z]{2}>", "", text).strip()

    @staticmethod
    def _configure_prompt(model, target_lang: str, strip_lang_tags: bool) -> None:
        if hasattr(model, "set_inference_prompt"):
            model.set_inference_prompt(target_lang or "auto")
            if hasattr(model, "decoding"):
                model.decoding.set_strip_lang_tags(strip_lang_tags, lang_tag_pattern=None)

    def _load_model(self, target_lang: str, strip_lang_tags: bool):
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is not None:
                return self._model

            import nemo.collections.asr as nemo_asr
            from nemo.collections.asr.parts.utils.transcribe_utils import get_inference_device

            self._device = get_inference_device(cuda=self.cuda, allow_mps=False)
            model = nemo_asr.models.ASRModel.from_pretrained(model_name=self.model_name)

            if hasattr(model.encoder, "set_default_att_context_size"):
                model.encoder.set_default_att_context_size(att_context_size=self.att_context_size)
            else:
                raise RuntimeError("Loaded ASR model does not support multiple cache-aware lookaheads.")

            self._configure_prompt(model, target_lang, strip_lang_tags)
            model = model.to(device=self._device, dtype=self._compute_dtype)
            model.eval()
            self._model = model
            return self._model

    def _make_streaming_buffer(self, model):
        from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

        return CacheAwareStreamingAudioBuffer(
            model=model,
            online_normalization=False,
            pad_and_drop_preencoded=False,
        )

    def _perform_streaming(self, model, streaming_buffer) -> list[str]:
        batch_size = len(streaming_buffer.streams_length)
        cache_last_channel, cache_last_time, cache_last_channel_len = model.encoder.get_initial_cache_state(
            batch_size=batch_size
        )
        previous_hypotheses = None
        pred_out_stream = None
        final_transcripts: list[str] = []

        with torch.inference_mode():
            for step_num, (chunk_audio, chunk_lengths) in enumerate(iter(streaming_buffer)):
                chunk_audio = chunk_audio.to(device=self._device, dtype=self._compute_dtype)
                chunk_lengths = chunk_lengths.to(device=self._device)
                (
                    pred_out_stream,
                    transcribed_texts,
                    cache_last_channel,
                    cache_last_time,
                    cache_last_channel_len,
                    previous_hypotheses,
                ) = model.conformer_stream_step(
                    processed_signal=chunk_audio,
                    processed_signal_length=chunk_lengths,
                    cache_last_channel=cache_last_channel,
                    cache_last_time=cache_last_time,
                    cache_last_channel_len=cache_last_channel_len,
                    keep_all_outputs=streaming_buffer.is_buffer_empty(),
                    previous_hypotheses=previous_hypotheses,
                    previous_pred_out=pred_out_stream,
                    drop_extra_pre_encoded=self._drop_extra_pre_encoded(model, step_num),
                    return_transcription=True,
                )
                final_transcripts = self._extract_text(transcribed_texts)

        return final_transcripts

    @staticmethod
    def _drop_extra_pre_encoded(model, step_num: int) -> int:
        if step_num == 0:
            return 0
        return model.encoder.streaming_cfg.drop_extra_pre_encoded

    @staticmethod
    def _extract_text(hypotheses) -> list[str]:
        texts = []
        for hyp in hypotheses:
            texts.append(getattr(hyp, "text", hyp))
        return texts
