from __future__ import annotations

"""Brain module — wraps the LLM backend (currently Ollama)."""

import ollama

from core.persistent_memory import parse_memory_json


class Brain:
	def __init__(self, config: dict):
		self.model = config.get("model", "llama3.2:3b")
		self.host = config.get("host", "http://localhost:11434")
		self.system_prompt = config.get("system_prompt", "You are a helpful assistant.")
		self.temperature = config.get("temperature", 0.7)
		self.max_tokens = config.get("max_tokens", 0)
		self.client = ollama.Client(host=self.host)
		self._verify()

	def _verify(self):
		"""Check that Ollama is running and the model is available."""
		try:
			models = self.client.list()
			available = [m.model for m in models.models]
			model_found = any(
				self.model in name or name.startswith(self.model)
				for name in available
			)
			if not model_found:
				print(f"[brain] Warning: model '{self.model}' not found locally.")
				print(f"[brain] Available models: {available}")
				print(f"[brain] Run: ollama pull {self.model}")
		except Exception as e:
			print(f"[brain] Could not connect to Ollama at {self.host}")
			print(f"[brain] Error: {e}")
			print(f"[brain] Make sure Ollama is running: ollama serve")
			raise

	def _prepare(self, messages: list[dict]) -> tuple[list[dict], dict]:
		"""Prepend system prompt and build options dict."""
		full_messages = [{"role": "system", "content": self.system_prompt}] + messages
		options = {"temperature": self.temperature}
		if self.max_tokens > 0:
			options["num_predict"] = self.max_tokens
		return full_messages, options

	def chat(self, messages: list[dict]) -> str:
		"""Send messages to the LLM and return the response text."""
		full_messages, options = self._prepare(messages)
		response = self.client.chat(
			model=self.model,
			messages=full_messages,
			options=options,
		)
		return response.message.content

	def chat_raw(
		self,
		messages: list[dict],
		temperature: float | None = None,
		max_tokens: int | None = None,
	) -> str:
		"""Send messages without prepending the personality system prompt.

		Used for structured agent tasks (planning, JSON extraction) where
		the personality prompt would interfere with output format.
		"""
		options = {"temperature": temperature if temperature is not None else self.temperature}
		tok = max_tokens if max_tokens is not None else self.max_tokens
		if tok > 0:
			options["num_predict"] = tok
		response = self.client.chat(
			model=self.model,
			messages=messages,
			options=options,
		)
		return response.message.content

	def chat_stream(self, messages: list[dict]):
		"""Stream a response token by token. Yields string chunks."""
		full_messages, options = self._prepare(messages)
		stream = self.client.chat(
			model=self.model,
			messages=full_messages,
			options=options,
			stream=True,
		)
		for chunk in stream:
			if chunk.message.content:
				yield chunk.message.content

	def extract_memory_items(self, user_message: str, assistant_message: str) -> dict[str, list[str]]:
		"""Extract durable memory items from the latest exchange."""
		system = (
			"You extract only high-value long-term memory from one conversation turn.\n"
			"Return JSON only with keys: soul_items, user_facts, memory_items.\n"
			"Most turns should return empty lists.\n"
			"Route each item to exactly one bucket:\n"
			"- soul_items: Jarvis identity/personality/operating principles/purpose.\n"
			"- user_facts: stable user preferences, identity, long-term habits.\n"
			"- memory_items: important project facts, decisions, plans, constraints to remember later.\n"
			"Store only durable items likely useful in future sessions.\n"
			"Never store small talk, pleasantries, one-off tasks, or paraphrases of the assistant reply.\n"
			"At most 1 item in each list.\n"
			"Each item must be explanatory and self-contained so it still makes sense weeks later.\n"
			"Prefer 1-2 full sentences (about 18-40 words), including enough context and why it matters."
		)
		prompt = (
			"[User message]\n"
			f"{user_message}\n\n"
			"[Assistant response]\n"
			f"{assistant_message}\n"
		)
		response = self.client.chat(
			model=self.model,
			messages=[
				{"role": "system", "content": system},
				{"role": "user", "content": prompt},
			],
			options={
				"temperature": 0.0,
				"num_predict": 260,
			},
		)
		return parse_memory_json(response.message.content or "")
