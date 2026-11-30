# Feature: Interactive Speech Recording and Dataset Preparation

## Objective

Implement an interactive microphone recording workflow in the existing `speech-dataset-generator` project.

The goal is to allow me to record my own voice directly from the terminal, automatically transcribe what I say, review the transcription, and decide whether to save or discard the recording.

After accepting a recording, the application should automatically:

1. Detect whether the speech is English or Tagalog.
2. Generate a filename based on the recognized sentence.
3. Save the original recording as a WAV file under the appropriate language directory.
4. Allow me to review and trim the recording.
5. Reuse the existing word-level extraction and metadata generation workflow.

This feature is primarily intended for collecting short speech samples for a children's word-reading game.

---

## 1. Expected User Experience

The workflow should look something like this:

### Step 1: Start recording

Run the application using a new recording mode:

```bash
python src/main.py --mode record
```

The application should:

- Detect available microphone input devices.
- Use the default microphone unless a device is explicitly selected.
- Display the recording status in the terminal.
- Allow recording to start and stop through keyboard controls.
- Preferably use SPACE to stop recording, with ENTER as an alternative if implementation constraints require it.
- Display the elapsed recording time.

Example:

```text
==================================================
Speech Dataset Generator - Recorder
==================================================

Microphone: Default Input Device
Sample Rate: 16000 Hz
Channels: Mono

[REC] Recording... 00:05

Press SPACE to stop recording.
```

Recording should not automatically stop after a short fixed duration. I should control when it ends.

### Step 2: Automatic transcription

While recording, implement transcription updates if technically feasible.

Preferred behavior:

- Capture microphone audio in short chunks.
- Transcribe completed chunks using faster-whisper.
- Display recognized text in the terminal.
- Keep recording while transcription happens.
- Avoid blocking the recording process while Whisper is processing.

Example:

```text
[REC] Recording... 00:08

Live transcription:
"The dog is running"

```

Important:
- Do not reload the Whisper model for every chunk.
- Reuse the loaded model.
- Avoid processing incomplete audio chunks.
- Handle transcription delays gracefully.
- Prevent duplicate words when combining chunk transcriptions.
- Do not treat partial transcription as the final transcript.

If reliable live transcription introduces excessive complexity, implement transcription immediately after stopping as the first version. Keep the architecture extensible for live transcription later.

### Step 3: Stop and review

When I stop recording:

1. Stop microphone capture.
2. Flush remaining audio buffers.
3. Save the recording temporarily.
4. Run a complete transcription on the entire recording.
5. Display the final transcript.

Example:

```text
==================================================
Recording Complete
==================================================

Duration: 00:08
Detected Language: English

Transcription:
"The dog is running"

What would you like to do?

[1] Save recording
[2] Record again
[3] Discard recording
[4] Edit transcription manually
```

The user must explicitly approve the recording before it becomes part of the dataset.

If transcription is incorrect, allow manual correction before saving.

### Step 4: Language organization

Automatically determine the language using Whisper's language detection.

Supported languages:

- English: en
- Tagalog/Filipino: tl

Expected directory structure:

```text
input/
└── audio/
    ├── english/
    │   └── speaker_001/
    │       └── the_dog_is_running.wav
    └── tagalog/
        └── speaker_001/
            └── ang_aso_ay_tumatakbo.wav
```

Requirements:

- Use the detected language to determine the destination directory.
- Do not rely exclusively on the detected language when the user explicitly selects a language.
- Allow manual language correction during review.
- Sanitize filenames.
- Convert spaces into underscores.
- Handle punctuation and invalid filesystem characters.
- Handle duplicate filenames without overwriting existing recordings.
- Keep the original recording in the input directory.

Filename examples:

```text
the_dog_is_running.wav
ang_aso_ay_tumatakbo.wav
the_cat_is_sleeping.wav
```

### Step 5: Recording confirmation and trimming

After accepting the recording, proceed to the existing dataset preparation workflow.

The application should:

1. Use the accepted recording as the source.
2. Display the transcription.
3. Identify recognized words and their timestamps.
4. Allow me to review the detected words.
5. Allow me to select which words should be extracted.
6. Export individual word clips using the existing `_clip_bounds()` and `run_ffmpeg()` implementations.
7. Preserve the existing audio normalization:
   - WAV
   - Mono
   - 16 kHz
   - PCM signed 16-bit

The existing padding configuration should remain configurable.

Do not discard the original recording after generating the word-level clips.

### Step 6: Dataset generation

Reuse the existing metadata structure.

Example:

```json
{
  "id": "WR001",
  "word": "dog",
  "language": "English",
  "grade_level": "Kindergarten",
  "audio_file": "english/speaker_001/the_dog_is_running/dog.wav",
  "transcription": "dog",
  "speaker_id": "speaker_001",
  "pronunciation": null,
  "start_time": 1.25,
  "end_time": 1.82
}
```

The existing metadata organization must remain:

```text
output/
├── audio/
│   ├── english/
│   └── tagalog/
└── metadata/
    ├── english/
    │   └── dataset.json
    └── tagalog/
        └── dataset.json
```

Preserve the existing WR ID generation and collision handling.

---

## 2. CLI Requirements

Add a new recording mode without breaking the existing modes.

Expected commands:

```bash
# Interactive microphone recording
python src/main.py --mode record

# Record using a specific language
python src/main.py --mode record --language en

# Record Tagalog
python src/main.py --mode record --language tl

# Record using a specific speaker
python src/main.py --mode record --speaker-id speaker_002

# Record using a different Whisper model
python src/main.py --mode record --model tiny
```

Existing commands must continue working:

```bash
python src/main.py --mode single --input input/audio/english/speaker_001/

python src/main.py --mode continuous --input input/audio/english/speaker_001/
```

Do not introduce breaking changes to the existing CLI.

---

## 3. Architecture and Implementation Guidelines

Keep the project modular.

Do not put all recording logic inside `main()` or `process_file()`.

Suggested structure:

```text
src/
├── main.py
├── recorder.py
├── transcriber.py
├── audio_processor.py
└── ...
```

Responsibilities:

### recorder.py
- Microphone discovery.
- Recording initialization.
- Audio stream management.
- Keyboard controls.
- Temporary audio capture.
- Recording duration tracking.

### transcriber.py
- Whisper model initialization.
- Full recording transcription.
- Language detection.
- Optional chunk-based transcription.
- Transcript correction support.

### audio_processor.py
- Audio normalization.
- WAV export.
- Filename generation.
- Audio trimming and word-level extraction.

Keep existing functions where they already fulfill these responsibilities. Refactor only when necessary.

### main.py
- CLI argument handling.
- Workflow orchestration.
- User interaction.
- Recording confirmation.
- Integration with the existing dataset generation process.

Avoid unnecessary abstractions.

---

## 4. Technical Constraints

My development environment:

- Linux Mint
- Python 3.12
- 4 GB RAM
- Intel Core i3-7020U
- CPU-only Whisper inference
- faster-whisper
- FFmpeg installed

Important considerations:

1. Use lightweight dependencies.
2. Avoid GPU requirements.
3. Use `tiny` as the default Whisper model.
4. Use `int8` CPU inference.
5. Do not load multiple Whisper models simultaneously.
6. Avoid storing unnecessarily large audio buffers in memory.
7. Use temporary files for intermediate recordings.
8. Ensure microphone recording does not freeze while transcription is running.
9. Clean up temporary recordings after successful processing or explicit discard.
10. Handle microphone errors, keyboard interruptions, and FFmpeg failures gracefully.

Before introducing a new dependency, explain why it is necessary.

---

## 5. Recording Quality Requirements

Use the following recording configuration by default:

| Setting | Value |
|---|---|
| Sample rate | 16000 Hz |
| Channels | Mono |
| Format | WAV |
| Encoding | PCM 16-bit |
| Input | Default microphone |

Allow configuration through CLI arguments where practical.

Do not assume the microphone supports the requested sample rate natively. If necessary, capture at a supported rate and resample through FFmpeg.

---

## 6. Important Safety and Data Integrity Rules

- Never overwrite existing recordings.
- Never automatically accept a recording.
- Never automatically add unreviewed recordings to the dataset.
- Allow recording again without restarting the application.
- Allow discarding recordings.
- Keep original accepted recordings separate from generated word clips.
- Preserve existing metadata.
- Do not reset existing WR IDs.
- Do not modify existing dataset entries unnecessarily.
- Avoid modifying unrelated project files.

---

## 7. Testing Requirements

Add tests for:

- Filename generation and sanitization.
- Language directory selection.
- Duplicate recording filenames.
- Recording acceptance and rejection.
- Transcription correction.
- Metadata integration.
- Existing single mode compatibility.
- Existing continuous mode compatibility.

Mock microphone input and Whisper where necessary.

Do not require an actual microphone to run automated tests.

---

## 8. Implementation Workflow

Work incrementally.

### Phase 1: Recording foundation
- Add microphone recording.
- Add start/stop controls.
- Save temporary WAV recordings.
- Implement recording cleanup.
- Test microphone functionality independently.

### Phase 2: Transcription and review
- Integrate faster-whisper.
- Implement full-recording transcription.
- Detect language.
- Display transcript.
- Implement accept, discard, rerecord, and manual correction.

### Phase 3: Dataset integration
- Automatically organize accepted recordings.
- Generate filenames from corrected transcripts.
- Reuse existing word-level extraction.
- Generate metadata.

### Phase 4: Optional live transcription
- Implement chunk-based transcription.
- Keep microphone recording independent from transcription.
- Handle duplicate and incomplete chunk results.
- Ensure final transcription is always generated from the complete recording.

### Phase 5: Testing and documentation
- Add automated tests.
- Update requirements.txt.
- Update README.md with installation and usage instructions.
- Update development documentation.

---

## 9. Agent Instructions

Before implementation:

1. Inspect the entire existing project.
2. Read README.md, requirements.txt, tests, and development-docs/01_Task.md.
3. Understand the current processing pipeline.
4. Identify which existing functions can be reused.
5. Present a short implementation plan before modifying files.

Do not rewrite the entire application.

Do not replace working functionality just to introduce the recording feature.

Prioritize a reliable recording and review workflow over complicated real-time transcription.

After implementation, provide:

- Summary of changes.
- New dependencies and their purpose.
- Commands to install and run.
- Manual microphone testing instructions.
- Automated test results.
- Known limitations.

The final result should feel like an interactive terminal-based speech dataset collection tool, not just another audio recording script.
