from __future__ import annotations

import os
import queue
import select
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

try:
    from .audio_processor import run_ffmpeg
except ImportError:  # pragma: no cover - when run as `python src/main.py`
    from audio_processor import run_ffmpeg

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1


class RecorderError(RuntimeError):
    """Raised when microphone capture cannot be started or completed."""


@dataclass
class InputDevice:
    index: int
    name: str
    channels: int
    default_samplerate: float
    is_default: bool = False


def _sounddevice():
    try:
        import sounddevice as sd
    except Exception as error:  # pragma: no cover - depends on environment
        raise RecorderError(
            "Microphone support requires the 'sounddevice' package and PortAudio. "
            "Install with: pip install sounddevice (and libportaudio2 on Linux)."
        ) from error
    return sd


def list_input_devices() -> list[InputDevice]:
    """Return available microphone input devices."""
    sd = _sounddevice()
    try:
        default_index = sd.default.device[0]
    except Exception:
        default_index = None
    devices: list[InputDevice] = []
    for index, device in enumerate(sd.query_devices()):
        channels = int(device.get("max_input_channels", 0))
        if channels <= 0:
            continue
        devices.append(InputDevice(
            index=index,
            name=str(device.get("name", f"device_{index}")),
            channels=channels,
            default_samplerate=float(device.get("default_samplerate", 0.0)),
            is_default=index == default_index,
        ))
    return devices


def default_input_name() -> str:
    sd = _sounddevice()
    try:
        return str(sd.query_devices(kind="input").get("name", "Default Input Device"))
    except Exception:
        return "Default Input Device"


def _keyboard_listener(stop_event: threading.Event) -> None:
    if not (sys.stdin and sys.stdin.isatty()):
        return
    try:
        import termios
        import tty
    except ImportError:  # pragma: no cover - non-POSIX
        return

    fd = sys.stdin.fileno()
    try:
        old_settings = termios.tcgetattr(fd)
    except Exception:
        return
    try:
        tty.setcbreak(fd)
        while not stop_event.is_set():
            readable, _, _ = select.select([sys.stdin], [], [], 0.1)
            if not readable:
                continue
            char = sys.stdin.read(1)
            if char in (" ", "\n", "\r"):
                stop_event.set()
                break
    except Exception:
        return
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        except Exception:
            pass


def _write_wave(target: Path, chunks: queue.Queue[bytes | None],
                samplerate: int, channels: int, counter: list[int],
                errors: list[BaseException]) -> None:
    try:
        with wave.open(str(target), "wb") as handle:
            handle.setnchannels(channels)
            handle.setsampwidth(2)
            handle.setframerate(samplerate)
            while True:
                data = chunks.get()
                if data is None:
                    break
                handle.writeframes(data)
                counter[0] += len(data)
    except BaseException as error:  # keep the failure visible to the caller
        errors.append(error)


def record_until_stop(output_path: Path, samplerate: int = DEFAULT_SAMPLE_RATE,
                      channels: int = DEFAULT_CHANNELS, device: int | None = None,
                      stop_event: threading.Event | None = None,
                      max_seconds: float | None = None,
                      show_status: bool = True) -> float:
    """Record from the microphone until SPACE/ENTER or max_seconds.

    Returns the recorded duration in seconds. Audio is written incrementally to
    avoid holding the whole recording in memory.
    """
    sd = _sounddevice()
    stop_event = stop_event or threading.Event()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    actual_rate = samplerate
    needs_resample = False
    try:
        sd.check_input_settings(device=device, channels=channels, samplerate=samplerate)
    except Exception:
        try:
            info = sd.query_devices(device, "input")
            actual_rate = int(info["default_samplerate"])
        except Exception as error:
            raise RecorderError(f"Could not determine a usable input sample rate: {error}") from error
        needs_resample = actual_rate != samplerate

    if show_status:
        if needs_resample:
            print(f"[WARN] Microphone does not support {samplerate} Hz; "
                  f"capturing at {actual_rate} Hz and resampling with FFmpeg.")
        print("\n[REC] Recording...")
        print("Press SPACE to stop recording (ENTER also works).\n")

    chunks: queue.Queue[bytes | None] = queue.Queue()
    counter = [0]
    errors: list[BaseException] = []
    raw_fd, raw_name = tempfile.mkstemp(suffix=".wav", dir=str(output_path.parent))
    os.close(raw_fd)
    temp_raw = Path(raw_name)

    writer = threading.Thread(
        target=_write_wave,
        args=(temp_raw, chunks, actual_rate, channels, counter, errors),
        daemon=True,
    )
    writer.start()

    def callback(indata, _frames, _time_info, _status_flag) -> None:
        chunks.put(bytes(indata))

    start = time.monotonic()
    listener = threading.Thread(target=_keyboard_listener, args=(stop_event,), daemon=True)
    listener.start()
    try:
        with sd.RawInputStream(samplerate=actual_rate, channels=channels, dtype="int16",
                               device=device, callback=callback):
            last_report = -1
            while not stop_event.is_set():
                elapsed = time.monotonic() - start
                if max_seconds is not None and elapsed >= max_seconds:
                    break
                second = int(elapsed)
                if show_status and second != last_report and second % 1 == 0:
                    print(f"\r[REC] Recording... {second // 60:02d}:{second % 60:02d}", end="",
                          flush=True)
                    last_report = second
                time.sleep(0.05)
    except KeyboardInterrupt:
        stop_event.set()
        raise
    except RecorderError:
        raise
    except Exception as error:
        raise RecorderError(f"Microphone capture failed: {error}") from error
    finally:
        stop_event.set()
        chunks.put(None)
        writer.join(timeout=10)
        if writer.is_alive():
            raise RecorderError("Timed out while finalizing the recording.")
        if show_status:
            print()
        if errors:
            raise RecorderError(f"Could not write the recording: {errors[0]}")

    duration = counter[0] / (channels * 2) / actual_rate if actual_rate else 0.0
    try:
        if needs_resample:
            run_ffmpeg(temp_raw, output_path)
        else:
            temp_raw.replace(output_path)
    finally:
        temp_raw.unlink(missing_ok=True)
    return duration
