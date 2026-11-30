# Recording Mode — Implementation Notes

Implementation companion for `02_task.md`. User-facing usage lives in `README.md`.

## Module responsibilities

| Module | Responsibility |
|---|---|
| `src/recorder.py` | Input device discovery, incremental WAV capture, SPACE/ENTER stop, elapsed time, sample-rate fallback. |
| `src/transcriber.py` | Single model load, full transcription, language detection, word/timestamp extraction, chunk helper. |
| `src/audio_processor.py` | FFmpeg normalization, filename sanitization/collision handling, recording filename generation, trimming. |
| `src/main.py` | CLI, interactive review menu, save/discard/rerecord, word selection, dataset orchestration. |

Existing `process_file()`, `_clip_bounds()`, metadata layout, and `WR###`
allocation are reused unchanged. `process_file()` gained an optional
`precomputed` parameter so record mode can reuse the review transcript instead of
transcribing twice.

## Flow

1. `--mode record` loads one Whisper model (CPU, `int8`).
2. `recorder.record_until_stop()` captures mono 16-bit PCM into a temporary WAV.
3. `transcriber.transcribe_audio()` produces the final transcript, detected
   language, and word timestamps.
4. Review menu: save, record again, discard, edit transcript, change language,
   trim, or quit.
5. On save, the accepted recording moves to
   `input/audio/<language>/<speaker>/<sentence>.wav` (never overwritten).
6. The user selects words to extract; `process_file()` reuses the review
   segments to export clips and write metadata.
7. Temporary working directories are removed on every path.

## Safety properties

- No recording is accepted without explicit user action.
- Duplicate sentence filenames get `_02`, `_03`, ... suffixes.
- Original accepted recordings stay in `input/`; generated clips stay in
  `output/audio/`.
- Existing `single`/`continuous` behavior and metadata IDs are preserved.

## Deliberate limitation

Live chunk-by-chunk transcription is not enabled. Transcription runs after stop
to keep CPU/memory use predictable on the target 4 GB, CPU-only machine.
`transcriber.transcribe_chunk()` exists for future live work.

## Tests

`tests/test_record.py` mocks the microphone, Whisper, FFmpeg, and user input. No
real microphone or model download is required:

```bash
python -m unittest discover -s tests -t . -v
```
