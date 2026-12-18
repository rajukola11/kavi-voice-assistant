# Kavi

An open-source, hands-free voice assistant for your laptop. Say "Kavi" and a command, and it does the task and answers out loud.

> **Status:** early and working on Ubuntu (X11). Windows and macOS support is planned, and help is very welcome. See [Contributing](#contributing).

Speech recognition and the voice both run locally on the laptop. Only the text of your command goes to OpenAI to decide what to do.

## How it works

1. **Listen** – the microphone waits for speech, and recording stops after a short pause.
2. **Transcribe** – faster-whisper (`small`) turns the speech into text on the GPU.
3. **Wake word** – Kavi ignores anything that doesn't start with "Kavi" (or "Hey Kavi").
4. **Think** – the OpenAI model picks a tool or just replies.
5. **Act** – Python runs the tool.
6. **Speak** – Piper reads the reply out loud.

After Kavi replies, follow-up commands for the next 8 seconds don't need the wake word.

## What it can do

| Say | Does |
|---|---|
| "Kavi, open Chrome / Firefox / Brave" | Opens that browser |
| "Kavi, close Chrome" | Closes it |
| "Kavi, volume 30" | Sets the system volume |
| "Kavi, make a folder called test" | Asks out loud, then creates `~/test` |
| "Bye Kavi" | Stops Kavi |

Kavi can also just chat and answer questions.

## Safety rules

- The API key lives in `.env`, which is git-ignored. The model never sees it.
- Kavi can only open and close apps from a fixed list.
- Folders can only be created inside the home folder. `.ssh`, `.gnupg`, `.aws`, `.env` and browser profiles are blocked.
- Kavi asks before doing anything risky.
- VS Code and the terminal can't be closed, because Kavi runs inside them.

## Setup

Tested on Ubuntu with X11 and a GTX 1650 (4 GB). Needs Python 3.10 or newer.

```bash
# system packages
sudo apt install libportaudio2 alsa-utils

# python environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# voice for Piper (about 60 MB, not in git)
mkdir -p voices && cd voices
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
cd ..
```

Create a `.env` file:

```
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o-mini
```

Then lock it down:

```bash
chmod 600 .env
```

## Run

```bash
source venv/bin/activate
python3 kavi.py
```

Stay quiet for a second at startup while Kavi measures the room noise. When it says "Kavi is ready", you can start giving commands.

The first run downloads the Whisper model (about 500 MB). It's slow and shows no progress bar, but it isn't stuck.

## Tuning

These settings are near the top of the voice section in `kavi.py`:

- `END_SILENCE` – how long a pause ends a command (default 0.8 s). Raise it if Kavi cuts you off.
- `AWAKE_SECONDS` – how long follow-ups work without the wake word.
- `WAKE_WORDS` – spellings Whisper might use for "Kavi".
- `WhisperModel("small", ...)` – switch to `"medium"` for better accuracy. It's slower and uses about 2 GB of VRAM.

## Platform support

| Platform | Status |
|---|---|
| Ubuntu / Linux (X11) | Working |
| Linux (Wayland) | Not tested. Needs `ydotool` instead of `xdotool` for future typing and clicking tools |
| Windows | Planned, help wanted |
| macOS | Planned, help wanted |

Linux-specific parts that need a version for each OS:
- Opening and closing apps (`subprocess` and `pkill`)
- Volume (`pactl`)
- Audio playback (`aplay`)

## Roadmap

- [ ] Browser profiles ("open chrome work")
- [ ] More tools: open files and projects, screenshots, type text (xdotool)
- [ ] Run at startup as a background service
- [ ] Split OS-specific code into `platforms/linux.py`, `windows.py` and `macos.py`
- [ ] Windows support
- [ ] macOS support
- [ ] Option to run the brain fully locally (Ollama)

## Contributing

Contributions are welcome, especially for Windows, macOS and Wayland support.

1. Fork the repo and create a branch: `git checkout -b feature/windows-volume`
2. Keep the safety rules: no secrets in prompts, an allowlist for apps, and a confirmation before anything risky.
3. Test on your machine and say which OS and version you used in the PR.
4. Open a pull request with a short description of the change.

Found a bug or have an idea? Open an issue.

## License

MIT. See [LICENSE](LICENSE).

## Author

Built by Raju Kola, an AI backend developer in Berlin.