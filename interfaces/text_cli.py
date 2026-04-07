from __future__ import annotations

"""Text CLI interface — terminal-based chat with streaming and slash commands."""

import sys

from core.agent import AgentExecutor
from core.brain import Brain
from core.capabilities import CapabilityContext
from core.conversation import Conversation
from core.runtime_state import RuntimeState


class TextCLI:
	def __init__(
		self,
		brain: Brain,
		conversation: Conversation,
		agent: AgentExecutor | None = None,
		stream: bool = True,
	):
		self.brain = brain
		self.conversation = conversation
		self.agent = agent
		self.stream = stream

	def run(self):
		print("=" * 50)
		print(f"  Local LLM Assistant")
		print(f"  Model: {self.brain.model}")
		print(f"  Type /quit to exit, /clear to reset")
		print("=" * 50)
		print()

		while True:
			try:
				user_input = input("You: ").strip()
			except (KeyboardInterrupt, EOFError):
				print("\nGoodbye!")
				break

			if not user_input:
				continue

			if user_input.startswith("/"):
				if self._handle_command(user_input):
					continue
				else:
					break

			self.conversation.add_user_message(user_input)
			messages = self.conversation.get_messages()

			print("\nAssistant: ", end="", flush=True)

			if self.agent:
				response = self.agent.run(messages)
				print(response)
			elif self.stream:
				response = self._stream_response(messages)
			else:
				response = self.brain.chat(messages)
				print(response)

			print()

			self.conversation.add_assistant_message(response)

	def _stream_response(self, messages: list[dict]) -> str:
		full_response = []
		try:
			for chunk in self.brain.chat_stream(messages):
				print(chunk, end="", flush=True)
				full_response.append(chunk)
		except Exception as e:
			print(f"\n[error] Stream failed: {e}")
			return ""
		return "".join(full_response)

	def _handle_command(self, cmd: str) -> bool:
		"""Handle slash commands. Returns True to continue, False to exit."""
		cmd = cmd.lower().strip()

		if cmd in ("/quit", "/exit", "/q"):
			print("Goodbye!")
			return False

		elif cmd == "/clear":
			self.conversation.clear()
			print("[Conversation cleared]\n")

		elif cmd == "/model":
			print(f"[Model: {self.brain.model}]")
			print(f"[Host: {self.brain.host}]")
			print(f"[Temperature: {self.brain.temperature}]\n")

		elif cmd == "/system":
			print(f"[System prompt]\n{self.brain.system_prompt}\n")

		elif cmd == "/help":
			print("[Commands]")
			print("  /clear   — reset conversation")
			print("  /model   — show model info")
			print("  /system  — show system prompt")
			print("  /quit    — exit\n")

		else:
			print(f"[Unknown command: {cmd}. Type /help for options.]\n")

		return True


if __name__ == "__main__":
	import yaml

	with open("config.yaml", "r") as f:
		config = yaml.safe_load(f)

	brain = Brain(config["llm"])
	modules = config.get("modules", {})
	agent = AgentExecutor(brain=brain, config=config.get("agent", {}))
	runtime_state = RuntimeState(
		config=config.get("runtime", {}),
		memory_config=config.get("memory", {}),
	)
	convo = Conversation(
		config=config["conversation"],
		brain=brain,
		memory_config=config.get("memory", {}),
		runtime_state=runtime_state,
	)
	capabilities = CapabilityContext(modules=modules, agent_config=config.get("agent", {}))
	convo.register_context_provider(capabilities.build_system_context)
	cli = TextCLI(brain, convo, agent=agent)
	cli.run()
