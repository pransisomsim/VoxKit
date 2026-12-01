from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

try:
    from .audio_processor import clean_word
except ImportError:  # pragma: no cover - when run as `python src/main.py`
    from audio_processor import clean_word


@dataclass
class TranscriptionResult:
    segments: list[Any]
    info: Any
    text: str
    language_code: str | None
    words: list[tuple[str, str, float, float]] = field(default_factory=list)

    @property
    def detected_language(self) -> str | None:
        if self.language_code:
            return self.language_code
        return getattr(self.info, "language", None)


def load_model(model_size: str = "tiny", device: str = "cpu",
               compute_type: str = "int8") -> WhisperModel:
    """Load a Whisper model once for reuse across recordings."""
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    setattr(model, "model_size_or_path", model_size)
    return model


def extract_words(segments: list[Any]) -> list[tuple[str, str, float, float]]:
    """Flatten word-level timestamps into (raw, clean, start, end) tuples."""
    words: list[tuple[str, str, float, float]] = []
    for segment in segments:
        for item in (getattr(segment, "words", None) or []):
            token = clean_word(item.word)
            if not token or item.start is None or item.end is None:
                continue
            words.append((item.word.strip(), token, float(item.start), float(item.end)))
    return words


def transcribe_audio(model: WhisperModel, audio_path: Path,
                     language: str | None = None, beam_size: int = 1) -> TranscriptionResult:
    """Transcribe an entire recording and collect word timestamps."""
    kwargs: dict[str, Any] = {
        "beam_size": beam_size,
        "word_timestamps": True,
        "vad_filter": True,
    }
    if language:
        kwargs["language"] = language
    segments, info = model.transcribe(str(audio_path), **kwargs)
    # faster-whisper returns a generator; consume it before returning.
    segment_list = list(segments)
    text = " ".join(segment.text.strip() for segment in segment_list).strip()
    code = language or getattr(info, "language", None)
    return TranscriptionResult(
        segments=segment_list,
        info=info,
        text=text,
        language_code=code,
        words=extract_words(segment_list),
    )


def transcribe_chunk(model: WhisperModel, audio_path: Path,
                     language: str | None = None) -> str:
    """Transcribe a short completed chunk; intended for future live transcription."""
    kwargs: dict[str, Any] = {"beam_size": 1, "vad_filter": True}
    if language:
        kwargs["language"] = language
    segments, _info = model.transcribe(str(audio_path), **kwargs)
    return " ".join(segment.text.strip() for segment in segments).strip()
