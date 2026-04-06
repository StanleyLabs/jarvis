# Local LLM Assistant

A modular local LLM assistant designed to run on macOS (development) and NVIDIA Jetson Orin Nano Super (deployment).

## Phases

- **Phase 1** — Text-based chat (CLI) ✅
- **Phase 2** — Voice input (STT) + voice output (TTS) ✅
- **Phase 3** — Camera perception + vision 🔜

## Setup

### 1. Install Ollama

**macOS:**

```bash
brew install ollama
```

**Jetson (ARM64 Linux):**

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### 2. Pull a model

```bash
ollama pull llama3.2:3b
```

For the Jetson with 8GB RAM, `llama3.2:3b` or `phi3:mini` are good starting points.

### 3. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Mac, this automatically installs `mlx-whisper` for GPU-accelerated STT. On Jetson/Linux, it's skipped (not compatible).

### 4. Configure

Edit `config.yaml` to set your model, system prompt, and enable/disable modules.

### 5. Run

```bash
python main.py
```

Or run the text CLI directly:

```bash
python -m interfaces.text_cli
```

## GPU Acceleration

STT (speech-to-text) auto-detects the best backend per platform:

| Platform | STT Backend | GPU | Notes |
|----------|-------------|-----|-------|
| macOS (Apple Silicon) | mlx-whisper | Metal (automatic) | ~7x faster than CPU. Installed via `pip`. |
| Jetson (aarch64) | faster-whisper | CUDA (opt-in) | PyPI wheels are CPU-only. See below for GPU. |

### Jetson GPU Setup

The `faster-whisper` pip package uses CTranslate2, whose aarch64 PyPI wheels are CPU-only. For GPU on Jetson:

1. **Build CTranslate2 from source** with CUDA enabled — see the [Jetson build docs](https://github.com/OpenNMT/CTranslate2/pull/2019).

2. Then set in `config.yaml`:

```yaml
voice:
  stt_device: 'cuda'
  stt_compute_type: 'float16'
```

CPU mode works out of the box and is fine for `tiny.en` / `base.en` models.

## Jetson Setup

The Jetson requires a few extra system packages and configuration.

### System dependencies

```bash
sudo apt install libportaudio2 portaudio19-dev espeak-ng
```

### Audio hardware

The Jetson has no built-in mic or speakers — you'll need a USB microphone and USB speaker/headphones (or an audio HAT).

To find your device indices:

```bash
python -c "import sounddevice; print(sounddevice.query_devices())"
```

Then set them in `config.yaml`:

```yaml
voice:
  audio_input_device: 1   # your USB mic index
  audio_output_device: 2  # your USB speaker index
```

## Project Structure

```
├── config.yaml            # Feature toggles + settings
├── main.py                # Entry point / orchestrator
├── requirements.txt
├── core/
│   ├── brain.py           # LLM interface (Ollama wrapper)
│   └── conversation.py    # Chat history + context management
├── interfaces/
│   ├── text_cli.py        # Phase 1: terminal REPL
│   ├── tts.py             # TTS backends (Kokoro, macOS say, espeak)
│   └── voice.py           # Phase 2: STT + wake word + voice loop
└── perception/
    └── camera.py           # Phase 3: vision pipeline (placeholder)
```
