"""Local LLM Assistant — entry point."""

import sys

import yaml
from pathlib import Path

from core.agent import AgentExecutor
from core.brain import Brain
from core.capabilities import CapabilityContext
from core.conversation import Conversation
from core.runtime_state import RuntimeState


def load_config(path: str = "config.yaml") -> dict:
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

	print("[main] Starting up...")
	brain = Brain(config["llm"])
	agent = AgentExecutor(brain=brain, config=config.get("agent", {}))
	runtime_state = RuntimeState(
		config=config.get("runtime", {}),
		memory_config=config.get("memory", {}),
	)
	conversation = Conversation(
		config=config["conversation"],
		brain=brain,
		memory_config=config.get("memory", {}),
		runtime_state=runtime_state,
	)
	capabilities = CapabilityContext(modules=modules, agent_config=config.get("agent", {}))
	conversation.register_context_provider(capabilities.build_system_context)

	if modules.get("camera", False):
		from perception.camera import CameraPerception
		camera = CameraPerception(config["camera"])
		def camera_context() -> str | None:
			description = camera.get_scene_description()
			if not description:
				return None
			return f"Camera observation: {description}"

		conversation.register_context_provider(camera_context)
		camera.start()
		print("[main] Camera perception: ON")

	if modules.get("voice", False):
		from interfaces.voice import VoiceInterface
		voice = VoiceInterface(config.get("voice", {}))
		print("[main] Voice interface: ON\n")
		voice.run(brain, conversation, agent=agent)

	elif modules.get("text_cli", True):
		from interfaces.text_cli import TextCLI
		cli = TextCLI(brain, conversation, agent=agent, stream=True)
		print("[main] Text CLI: ON\n")
		cli.run()


if __name__ == "__main__":
	main()
