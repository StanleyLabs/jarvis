from __future__ import annotations

"""Camera perception module — Phase 3 placeholder."""

import threading
import time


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
			"Camera module not yet implemented. Set modules.camera: false in config.yaml"
		)

	def start(self):
		self._running = True
		self._thread = threading.Thread(target=self._capture_loop, daemon=True)
		self._thread.start()

	def stop(self):
		self._running = False

	def get_scene_description(self) -> str | None:
		"""Context provider for Conversation.register_context_provider()."""
		return self._latest_description

	def _capture_loop(self):
		while self._running:
			time.sleep(self.caption_interval)
