from __future__ import annotations

"""
Camera perception module — Phase 3 (placeholder).

Two planned modes:
  1. "yolo" — YOLOv8 object detection → text descriptions
     Fast, lightweight, good for Jetson. Generates structured
     scene descriptions that get injected into LLM context.

  2. "llava" — Multimodal LLM via Ollama
     Slower but richer understanding. Sends frames directly
     to a vision-language model for open-ended descriptions.

This module registers as a context provider with Conversation,
so the LLM automatically receives scene updates.
"""

import time
import threading


class CameraPerception:
	def __init__(self, config: dict):
		self.device = config.get("device", 0)
		self.resolution = config.get("resolution", [640, 480])
		self.fps = config.get("fps", 15)
		self.detector = config.get("detector", "yolo")
		self.caption_interval = config.get("caption_interval", 5.0)

		self._latest_description: str | None = None
		self._running = False

		raise NotImplementedError(
			"Camera module not yet implemented. "
			"Set modules.camera: false in config.yaml"
		)

	def start(self):
		"""Start the camera capture and detection loop in a background thread."""
		# Phase 3: open camera, start detection thread
		self._running = True
		self._thread = threading.Thread(target=self._capture_loop, daemon=True)
		self._thread.start()

	def stop(self):
		"""Stop the camera loop."""
		self._running = False

	def get_scene_description(self) -> str | None:
		"""
		Context provider for Conversation.register_context_provider().

		Returns the latest scene description, or None if nothing
		interesting is happening.
		"""
		return self._latest_description

	def _capture_loop(self):
		"""Background loop: capture frames and run detection."""
		# Phase 3: opencv capture → YOLO/LLaVA → update self._latest_description
		while self._running:
			time.sleep(self.caption_interval)