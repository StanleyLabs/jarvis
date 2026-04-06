from __future__ import annotations

"""TTS backends and text normalization for speech output."""

import asyncio
import logging
import platform
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import sounddevice as sd
from num2words import num2words

logging.getLogger("phonemizer").addFilter(lambda _: False)

# ─── Kokoro model paths ─────────────────────────────────────────

MODELS_DIR = Path(__file__).parent.parent / "models"
KOKORO_ONNX_PATH = MODELS_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES_PATH = MODELS_DIR / "voices-v1.0.bin"
KOKORO_ONNX_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"


# ─── Text normalization ─────────────────────────────────────────

def normalize_text_for_speech(text: str) -> str:
	"""Convert numbers, currency, percentages, and ordinals into speakable words."""

	def replace_currency(m):
		symbol, amount = m.group(1), m.group(2).replace(",", "")
		name = {"$": "dollar", "£": "pound", "€": "euro"}.get(symbol, symbol)
		try:
			val = float(amount)
			if val == int(val):
				words = num2words(int(val))
				return f"{words} {name}{'s' if int(val) != 1 else ''}"
			dollars, cents = int(val), round((val - int(val)) * 100)
			d_word = num2words(dollars) if dollars else "zero"
			c_word = num2words(cents)
			return f"{d_word} {name}{'s' if dollars != 1 else ''} and {c_word} cent{'s' if cents != 1 else ''}"
		except (ValueError, OverflowError):
			return m.group(0)

	text = re.sub(r'([$£€])([\d,]+\.?\d*)', replace_currency, text)

	def replace_percent(m):
		try:
			val = float(m.group(1).replace(",", ""))
			return f"{num2words(int(val) if val == int(val) else val)} percent"
		except (ValueError, OverflowError):
			return m.group(0)

	text = re.sub(r'([\d,]+\.?\d*)%', replace_percent, text)

	def replace_ordinal(m):
		try:
			return num2words(int(m.group(1)), to="ordinal")
		except (ValueError, OverflowError):
			return m.group(0)

	text = re.sub(r'(\d+)(?:st|nd|rd|th)\b', replace_ordinal, text)

	def replace_negative(m):
		try:
			val = float(m.group(1).replace(",", ""))
			return f"negative {num2words(int(val) if val == int(val) else val)}"
		except (ValueError, OverflowError):
			return m.group(0)

	text = re.sub(r'-(\d[\d,]*\.?\d*)', replace_negative, text)

	def replace_number(m):
		num_str = m.group(0).replace(",", "")
		try:
			return num2words(float(num_str) if "." in num_str else int(num_str))
		except (ValueError, OverflowError):
			return m.group(0)

	text = re.sub(r'\d{1,3}(?:,\d{3})+(?:\.\d+)?', replace_number, text)
	text = re.sub(r'\b\d+\.\d+\b', replace_number, text)
	text = re.sub(
		r'\b(\d{2,})\b',
		lambda m: replace_number(m) if not re.search(r'[/$£€%]', text[max(0, m.start()-1):m.start()]) else m.group(0),
		text,
	)

	return text


# ─── TTS backends ────────────────────────────────────────────────

class KokoroTTS:
	"""High-quality neural TTS using Kokoro-82M via ONNX runtime."""

	def __init__(self, voice: str = "af_heart", speed: float = 1.0, lang: str = "en-us"):
		from kokoro_onnx import Kokoro

		if not KOKORO_ONNX_PATH.exists() or not KOKORO_VOICES_PATH.exists():
			print("[tts] Kokoro model files not found. Downloading...")
			self.download_models()

		self.voice = voice
		self.speed = speed
		self.lang = lang
		self.kokoro = Kokoro(str(KOKORO_ONNX_PATH), str(KOKORO_VOICES_PATH))
		print(f"[tts] Kokoro ready (voice={voice}, speed={speed})")

	def speak(self, text: str):
		if not text.strip():
			return
		text = normalize_text_for_speech(text)
		asyncio.run(self._speak_stream(text))

	async def _speak_stream(self, text: str):
		stream = self.kokoro.create_stream(text, voice=self.voice, speed=self.speed, lang=self.lang)
		async for samples, sample_rate in stream:
			sd.play(samples, sample_rate)
			sd.wait()

	def speak_sync(self, text: str):
		"""Non-streaming fallback — synthesize all at once, then play."""
		if not text.strip():
			return
		text = normalize_text_for_speech(text)
		samples, sample_rate = self.kokoro.create(text, voice=self.voice, speed=self.speed, lang=self.lang)
		sd.play(samples, sample_rate)
		sd.wait()

	@staticmethod
	def download_models():
		"""Download Kokoro ONNX model and voice files."""
		MODELS_DIR.mkdir(parents=True, exist_ok=True)
		for url, path in [(KOKORO_ONNX_URL, KOKORO_ONNX_PATH), (KOKORO_VOICES_URL, KOKORO_VOICES_PATH)]:
			if path.exists():
				print(f"[tts] Already exists: {path.name}")
				continue
			print(f"[tts] Downloading {path.name}...")
			urllib.request.urlretrieve(url, str(path))
			size_mb = path.stat().st_size / (1024 * 1024)
			print(f"[tts] Downloaded {path.name} ({size_mb:.1f} MB)")

	@staticmethod
	def list_voices():
		"""Print available Kokoro voice options."""
		voices = {
			"American Female": [
				"af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica",
				"af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
			],
			"American Male": ["am_adam", "am_echo", "am_eric", "am_liam", "am_michael", "am_onyx"],
			"British Female": ["bf_emma", "bf_isabella"],
			"British Male": ["bm_george", "bm_lewis"],
		}
		for category, names in voices.items():
			print(f"\n  {category}:")
			for name in names:
				print(f"    {name}")


class MacOSTTS:
	"""macOS built-in `say` command."""
	def __init__(self, voice: str = "Samantha", rate: int = 190):
		self.voice = voice
		self.rate = rate

	def speak(self, text: str):
		subprocess.run(["say", "-v", self.voice, "-r", str(self.rate), text], check=True)


class EspeakTTS:
	"""espeak/espeak-ng — available on most Linux distributions."""
	def __init__(self):
		self._cmd = shutil.which("espeak-ng") or shutil.which("espeak")
		if not self._cmd:
			raise RuntimeError(
				"Neither espeak-ng nor espeak found. "
				"Install with: sudo apt install espeak-ng"
			)

	def speak(self, text: str):
		subprocess.run([self._cmd, text], check=True, capture_output=True)


def get_tts_backend(config: dict):
	"""Initialize the best available TTS. Priority: Kokoro → macOS say → espeak."""
	if config.get("tts_backend", "kokoro") == "kokoro":
		try:
			return KokoroTTS(
				voice=config.get("kokoro_voice", "af_heart"),
				speed=config.get("kokoro_speed", 1.0),
				lang=config.get("kokoro_lang", "en-us"),
			)
		except Exception as e:
			print(f"[tts] Kokoro init failed: {e}")
			print("[tts] Falling back to system TTS...")

	if platform.system() == "Darwin":
		voice = config.get("macos_voice", "Samantha")
		rate = config.get("macos_rate", 190)
		print(f"[tts] Using macOS say (voice={voice})")
		return MacOSTTS(voice=voice, rate=rate)

	tts = EspeakTTS()
	print(f"[tts] Using {Path(tts._cmd).name} (fallback)")
	return tts
