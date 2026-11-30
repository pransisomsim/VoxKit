# Speech Dataset Generator (V1)

Local speech-to-dataset starter for English and Filipino recordings.

## Requirements

- Python 3.10+
- FFmpeg installed and available on PATH
- Internet for the first Whisper model download

## Setup (Linux Mint)

```bash
sudo apt update
sudo apt install ffmpeg python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put audio files in `input/audio/`.

## Modes

One recording contains one target word:

```bash
python src/main.py --mode single --language auto --word dog
```

The `--word` argument is optional. Supplying it is recommended because the transcript can be imperfect.

A recording contains a sentence or passage; export one clip per recognized word:

```bash
python src/main.py --mode continuous --language auto
```

For a known language, use `--language en` or `--language tl`. `auto` asks Whisper to detect one primary language per recording.

Other options:

```bash
python src/main.py --mode continuous --language tl --model tiny \
  --grade-level Kindergarten --speaker-id speaker_001
```

## Output

- `output/audio/`: individual mono 16 kHz WAV clips
- `output/metadata/dataset.json`: accumulated JSON array

The script appends to the existing dataset and continues the `WR###` IDs.
`pronunciation` is `null` until a separate phonetic annotation/scoring stage exists.

## Important limitations

- Whisper's language detection is per recording, not reliable word-by-word language identification. Code-switching within one recording may be mislabeled.
- Automatic transcription can make mistakes. Review transcripts and clips before using them as ground-truth training data.
- Word timestamps are approximate. A small padding is added around each segment to avoid cutting off consonants.
- In `single` mode, the entire recording is one sample. Use it only when the recording is intended to contain one target word.
- Speaker IDs are supplied by you; this starter does not perform speaker diarization.
- `pronunciation: null` does not mean the pronunciation is correct or incorrect.
