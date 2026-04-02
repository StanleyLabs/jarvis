from __future__ import annotations

"""
Text CLI interface — Phase 1 terminal-based chat.

Supports both streaming and non-streaming responses.
Special commands:
  /clear   — reset conversation history
  /model   — show current model info
  /system  — show the system prompt
  /quit    — exit (also ctrl+c or ctrl+d)
"""

import sys

from core.brain import Brain
from core.conversation import Conversation


class TextCLI:
	def __init__(self, brain: Brain, conversation: Conversation, stream: bool = True):
		self.brain = brain
		self.conversation = conversation
		self.stream = stream

	def run(self):
		"""Main REPL loop."""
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

			# Handle commands
			if user_input.startswith("/"):
				if self._handle_command(user_input):
					continue
				else:
					break

			# Add user message to history
			self.conversation.add_user_message(user_input)

			# Get the full message list (includes any context injections)
			messages = self.conversation.get_messages()

			# Get response from LLM
			print("\nAssistant: ", end="", flush=True)

			if self.stream:
				response = self._stream_response(messages)
			else:
				response = self.brain.chat(messages)
				print(response)

			print()  # newline after response

			# Store the response in history
			self.conversation.add_assistant_message(response)

	def _stream_response(self, messages: list[dict]) -> str:
		"""Stream response and return the full text."""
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
		"""
		Handle slash commands.
		Returns True to continue the loop, False to exit.
		"""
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


# Allow running directly: python -m interfaces.text_cli
if __name__ == "__main__":
	import yaml

	with open("config.yaml", "r") as f:
		config = yaml.safe_load(f)

	brain = Brain(config["llm"])
	convo = Conversation(config["conversation"])
	cli = TextCLI(brain, convo)
	cli.run()