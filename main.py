"""
Local LLM Assistant — Main entry point.

Reads config.yaml, initializes enabled modules, and wires them together.
"""

import sys
import yaml
from pathlib import Path

from core.brain import Brain
from core.conversation import Conversation


def load_config(path: str = "config.yaml") -> dict:
	"""Load and return the YAML config."""
	config_path = Path(path)
	if not config_path.exists():
		print(f"[main] Config not found: {path}")
		print(f"[main] Copy config.yaml.example to config.yaml and edit it.")
		sys.exit(1)

	with open(config_path, "r") as f:
		return yaml.safe_load(f)


def main():
	config = load_config()
	modules = config.get("modules", {})

	# Initialize core
	print("[main] Starting up...")
	brain = Brain(config["llm"])
	conversation = Conversation(config["conversation"])

	# Phase 3: Camera perception
	if modules.get("camera", False):
		from perception.camera import CameraPerception
		camera = CameraPerception(config["camera"])
		conversation.register_context_provider(camera.get_scene_description)
		camera.start()
		print("[main] Camera perception: ON")

	# Phase 2: Voice interface (takes priority over text CLI)
	if modules.get("voice", False):
		from interfaces.voice import VoiceInterface
		voice = VoiceInterface(config.get("voice", {}))
		print("[main] Voice interface: ON\n")
		voice.run(brain, conversation)

	# Phase 1: Text CLI (default fallback)
	elif modules.get("text_cli", True):
		from interfaces.text_cli import TextCLI
		cli = TextCLI(brain, conversation, stream=True)
		print("[main] Text CLI: ON\n")
		cli.run()


if __name__ == "__main__":
	main()