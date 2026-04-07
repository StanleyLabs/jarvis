from __future__ import annotations

"""Agent executor — all routing decisions made by LLM intent classification."""

import datetime as dt
import json
import re

from core.brain import Brain
from core.tools import ToolError, ToolRegistry


class AgentExecutor:
	"""Classifies user intent via LLM, then routes to the appropriate handler.

	A single LLM call handles both intent classification and search query
	extraction, reducing latency and improving accuracy for mixed messages.
	"""

	_PRONOUN_RE = re.compile(r"\b(it|its|they|them|their|that|this)\b", re.I)

	def __init__(self, brain: Brain, config: dict | None = None):
		config = config or {}
		self.brain = brain
		self.enabled = bool(config.get("enabled", True))
		self.tool_registry = ToolRegistry(config.get("tools", {}))
		self._search_context: str | None = None
		self._search_topic: str | None = None
		self._prior_facts: str = ""

	# ── public entry point ───────────────────────────────────────

	def run(self, messages: list[dict]) -> str:
		if not self.enabled:
			return self.brain.chat(messages)

		last = self._last_user_msg(messages)
		core = self._extract_core_question(last)
		intent, query = self._classify_and_route(core, messages)

		# Safety net: if the classifier says CHAT but the message mentions
		# a real-world entity AND asks a question, it's likely a factual
		# query the model missed (e.g. "Can you tell me about Artemis 2").
		if intent == "CHAT" and self._has_factual_signal(core):
			intent = "SEARCH"

		# Single lowercase words shouldn't trigger a web search
		# (prevents "nice" → searching for Nice, France) but may still
		# be valid CORRECTIONs ("nope", "wrong") so only override SEARCH.
		if intent == "SEARCH" and len(core.split()) == 1 and core[0].islower():
			intent = "CHAT"

		# Multi-word reactions starting with casual words ("nice that's cool",
		# "cool thanks") shouldn't trigger a search either.
		if (
			intent == "SEARCH"
			and core.split()[0].lower().rstrip("!.,?'") in self._REACTION_STARTERS
			and not self._has_factual_signal(core)
		):
			intent = "CHAT"

		# Short reactions ("wow that's cool") aren't follow-up questions,
		# but longer statements ("it launched on April 1st") may carry
		# real information (e.g. a correction) so leave those alone.
		if (
			intent == "FOLLOW_UP"
			and not self._is_question(last)
			and len(core.split()) <= 4
		):
			intent = "CHAT"

		if intent == "TIME":
			return self._format_time(last)

		if intent == "MATH":
			return self._handle_math(last)

		if intent in ("SEARCH", "FOLLOW_UP", "CORRECTION"):
			topic = self._search_topic or self._extract_topic_name(core)
			self._prior_facts = self._gather_prior_facts(topic, messages)

		if intent == "SEARCH":
			search_q = query if query else core
			search_q = self._resolve_pronouns(search_q)
			result = self._do_search(search_q)
			if result is not None:
				return result

		if intent == "CORRECTION":
			return self._handle_correction(last, messages)

		if intent == "FOLLOW_UP" and self._search_context:
			return self._answer_from_search_context(last)

		# CHAT — use limited context so the model can't parrot old facts
		return self._handle_chat(last, messages)

	# ── intent classification ────────────────────────────────────

	def _classify_and_route(
		self, message: str, messages: list[dict]
	) -> tuple[str, str]:
		"""Classify intent via LLM. Default is SEARCH — the model must
		actively opt OUT by recognizing a specific non-search pattern."""
		topic_line = (
			f"Active topic: {self._search_topic}"
			if self._search_topic
			else "No active topic."
		)
		recent = self._recent_context(messages, turns=3)

		resp = self.brain.chat_raw(
			[
				{
					"role": "system",
					"content": (
						"You are Jarvis. Reply ONE word: SEARCH, TIME, MATH, FOLLOW_UP, CORRECTION, or CHAT.\n\n"
						"SEARCH — about the real world: facts, events, people, science\n"
						"TIME — current time or date\n"
						"MATH — calculation\n"
						"FOLLOW_UP — more about the active topic\n"
						"CORRECTION — says previous answer was wrong OR gives the right answer\n"
						"CHAT — greetings, thanks, reactions, YOUR preferences/opinions\n\n"
						"'tell me about X' / 'what is X' = SEARCH\n"
						"'nope' / 'wrong' / 'no, it was X' / 'actually X happened on Y' = CORRECTION\n"
						"'what's up' / 'your favorite' / 'do you like' = CHAT"
					),
				},
				{
					"role": "user",
					"content": (
						f"{topic_line}\n"
						f"Recent:\n{recent}\n"
						f"User: \"{message}\""
					),
				},
			],
			temperature=0.0,
			max_tokens=10,
		)

		return self._parse_classification(resp)

	def _parse_classification(self, resp: str) -> tuple[str, str]:
		"""Parse classifier output — robust to verbose or multi-line responses."""
		raw = resp.strip()

		# Try every line for the CATEGORY|query pipe format
		for ln in raw.split("\n"):
			ln = ln.strip()
			if "→" in ln:
				ln = ln.split("→")[-1].strip()
			if "|" in ln:
				parts = ln.split("|", 1)
				tag = parts[0].strip().upper()
				query = parts[1].strip().strip("\"'") if len(parts) > 1 else ""
				for kw in ("SEARCH", "TIME", "MATH", "CORRECTION", "FOLLOW", "CHAT"):
					if kw in tag:
						intent = "FOLLOW_UP" if kw == "FOLLOW" else kw
						return intent, query

		# Fallback: keyword match anywhere in the response.
		# Check specific categories first; SEARCH is the ultimate default.
		upper = raw.upper()
		for kw in ("TIME", "MATH", "CORRECTION", "FOLLOW", "CHAT"):
			if kw in upper:
				intent = "FOLLOW_UP" if kw == "FOLLOW" else kw
				return intent, ""

		# Anything else — including "SEARCH" or unrecognized output — is SEARCH
		return "SEARCH", ""

	def _recent_context(self, messages: list[dict], turns: int = 3) -> str:
		"""Last few exchanges for the classifier to understand conversation flow."""
		recent = messages[-(turns * 2) :] if len(messages) > turns * 2 else messages
		lines = []
		for m in recent:
			role = m.get("role", "")
			content = str(m.get("content", "")).strip()
			if not content:
				continue
			if role == "user":
				lines.append(f"User: {content}")
			elif role == "assistant":
				short = content[:150] + "..." if len(content) > 150 else content
				lines.append(f"Assistant: {short}")
		return "\n".join(lines) if lines else "(no prior messages)"

	# ── time (pure code, no LLM) ────────────────────────────────

	def _format_time(self, message: str) -> str:
		now = dt.datetime.now().astimezone()
		day = now.strftime("%A")
		month = now.strftime("%B")
		date_num = now.day
		year = now.year
		hour = now.hour
		minute = now.minute

		time_12h = now.strftime("%I:%M %p").lstrip("0")
		if hour < 12:
			period = "in the morning"
		elif hour < 17:
			period = "in the afternoon"
		elif hour < 21:
			period = "in the evening"
		else:
			period = "at night"

		lower = message.lower()
		wants_time = "time" in lower
		wants_day = "day" in lower
		wants_date = "date" in lower

		if wants_time and not wants_day and not wants_date:
			if minute == 0:
				return f"It's {now.strftime('%I').lstrip('0')} o'clock {period}."
			return f"It's {time_12h} {period}."

		if wants_day and not wants_date and not wants_time:
			return f"Today is {day}."

		return f"Today is {day}, {month} {date_num}, {year}. It's {time_12h} {period}."

	# ── math (pure code, no LLM) ────────────────────────────────

	def _handle_math(self, message: str) -> str:
		expr = self._extract_math(message)
		if not expr:
			return self.brain.chat([{"role": "user", "content": message}])
		try:
			result = self.tool_registry.run("math_eval", expr)
			return self._format_math(expr, result)
		except ToolError:
			return self.brain.chat([{"role": "user", "content": message}])

	def _format_math(self, expr: str, result: str) -> str:
		try:
			val = float(result)
			if val == int(val) and abs(val) < 1e15:
				formatted = str(int(val))
			else:
				formatted = f"{val:.4g}"
		except ValueError:
			formatted = result
		return f"{expr} is {formatted}."

	def _extract_math(self, text: str) -> str | None:
		text = text.replace("divided by", "/").replace("times", "*")
		text = text.replace("plus", "+").replace("minus", "-")
		match = re.search(r"[\d\.\(\)]+[\s\d\.\+\-\*\/\^\(\)]+[\d\.\)]+", text)
		if match:
			return match.group(0).replace("^", "**").strip()
		return None

	# ── web search ──────────────────────────────────────────────

	def _maybe_add_date(self, query: str) -> str:
		"""Append current month/year unless the query already targets a specific year."""
		if re.search(r"\b(1[89]\d{2}|20[0-2]\d)\b", query):
			return query
		now = dt.datetime.now().astimezone()
		return f"{query} {now.strftime('%B %Y')}"

	def _do_search(self, query: str) -> str | None:
		clean_query = query.strip()
		if not clean_query or len(clean_query) < 2:
			return None
		dated_query = self._maybe_add_date(clean_query)
		try:
			raw = self.tool_registry.run("web_search", dated_query)
			self._search_context = raw
			self._search_topic = self._extract_topic_name(clean_query)
			return self._summarize_search(raw, clean_query)
		except ToolError:
			self._search_context = None
			self._search_topic = None
			return "I tried to search but couldn't connect. Please try again."

	def _handle_correction(self, user_msg: str, messages: list[dict]) -> str:
		"""Re-search based on what the user is correcting."""
		topic = self._extract_correction_topic(user_msg, messages)
		result = self._do_search(topic)
		return result if result else "I couldn't find updated information. Please try again."

	def _extract_correction_topic(
		self, user_msg: str, messages: list[dict]
	) -> str:
		"""Figure out what the user wants from their correction."""
		last_assistant = self._last_assistant_msg(messages)
		resp = self.brain.chat_raw(
			[
				{
					"role": "system",
					"content": (
						"The user is saying the assistant's answer was wrong.\n"
						"Extract the topic they want corrected information about.\n"
						"Reply with ONLY the search topic. No explanation.\n\n"
						"Examples:\n"
						"Assistant talked about population → user says 'that's wrong' "
						"→ world population\n"
						"Assistant talked about Artemis II → user says 'nope' "
						"→ Artemis II"
					),
				},
				{
					"role": "user",
					"content": (
						f"Assistant said: {last_assistant[:200]}\n"
						f"User replied: {user_msg}\n\n"
						"What topic does the user want?"
					),
				},
			],
			temperature=0.0,
			max_tokens=25,
		)
		clean = resp.strip().strip("\"'")
		return (
			clean
			if clean and len(clean) >= 2
			else (self._search_topic or "latest news")
		)

	def _last_assistant_msg(self, messages: list[dict]) -> str:
		for m in reversed(messages):
			if m.get("role") == "assistant":
				return str(m.get("content", "")).strip()
		return ""

	def _answer_from_search_context(self, query: str) -> str:
		today = dt.datetime.now().astimezone().strftime("%B %d, %Y")
		no_repeat = ""
		if self._prior_facts:
			no_repeat = (
				"\n- The user ALREADY knows these facts — do NOT repeat them, "
				"provide NEW information instead:\n"
				f"{self._prior_facts}\n"
			)
		resp = self.brain.chat_raw(
			[
				{
					"role": "system",
					"content": (
						f"Topic: {self._search_topic}\n"
						f"Today's date is {today}.\n\n"
						"Answer the user's question using ONLY the information below.\n"
						"RULES:\n"
						"- State ONLY facts from the information below.\n"
						"- NEVER use your training data or prior knowledge.\n"
						"- NEVER mention 'search results' or 'provided information'.\n"
						"- If the information doesn't answer the question, say "
						"'I don't have details on that yet.'\n"
						"- 2-3 SHORT sentences. Under 350 characters.\n"
						"- No URLs, markdown, or bullet points.\n"
						"- Speak naturally as if you know the facts."
						f"{no_repeat}"
					),
				},
				{
					"role": "user",
					"content": (
						f"INFORMATION:\n{self._search_context}\n\n"
						f"Question: {query}\n\n"
						"Answer naturally."
					),
				},
			],
			temperature=0.0,
		)
		answer = self._sanitize(resp)
		if not answer or self._is_refusal(answer):
			result = self._do_search(query)
			return result if result else "I'm not sure about that. Can you ask again?"
		return answer

	def _summarize_search(self, raw_results: str, query: str) -> str:
		today = dt.datetime.now().astimezone().strftime("%B %d, %Y")
		no_repeat = ""
		if self._prior_facts:
			no_repeat = (
				"\n- The user ALREADY knows these facts — do NOT repeat them, "
				"provide NEW information instead:\n"
				f"{self._prior_facts}\n"
			)
		resp = self.brain.chat_raw(
			[
				{
					"role": "system",
					"content": (
						f"Topic: {query}\n"
						f"Today's date is {today}.\n\n"
						"Summarize the search results below about this topic.\n"
						"RULES:\n"
						"- Use ONLY facts from the search results.\n"
						"- Do NOT use your training data or prior knowledge.\n"
						"- Use the EXACT names, dates, and numbers from the results.\n"
						"- Do NOT substitute similar names (e.g. do not say "
						"'Artemis I' if the results say 'Artemis II').\n"
						"- 2-3 SHORT sentences. Under 350 characters.\n"
						"- No URLs, markdown, or bullet points.\n"
						"- Speak naturally as if you know the facts."
						f"{no_repeat}"
					),
				},
				{
					"role": "user",
					"content": (
						f"SEARCH RESULTS:\n{raw_results}\n\n"
						"Summarize the key facts. Use exact names and dates from above."
					),
				},
			],
			temperature=0.0,
		)
		return self._sanitize(resp) or self._sanitize(raw_results)

	# ── refusal recovery ─────────────────────────────────────────

	def _is_refusal(self, text: str) -> bool:
		if not text:
			return False
		lower = text.lower()
		return any(
			p in lower
			for p in (
				"i can't",
				"i cannot",
				"i don't have",
				"i dont have",
				"unable to",
				"not available",
				"training data",
				"knowledge cutoff",
				"data cutoff",
				"no cloud",
				"no internet",
				"no information",
				"don't have details",
			)
		)

	def _try_search_recovery(self, query: str) -> str | None:
		if not self.tool_registry.web_search_enabled:
			return None
		try:
			return self._do_search(query)
		except Exception:
			return None

	# ── chat (limited context to prevent repetition) ────────────

	def _handle_chat(self, last: str, messages: list[dict]) -> str:
		"""Brief social response with NO factual context.

		Including prior assistant messages causes the 3B model to
		second-guess its own search-backed answers using stale training
		data.  We deliberately provide only the personality prompt and
		the user's message so the model stays in "small talk" mode.
		"""
		chat_msgs = [
			{"role": "system", "content": self.brain.system_prompt},
			{
				"role": "system",
				"content": (
					"You are mid-conversation. The user is being casual. "
					"Reply with 1 SHORT friendly sentence. "
					"Do NOT greet, introduce yourself, or ask what they need help with. "
					"Do NOT reference any facts or topics. Just be warm and brief."
				),
			},
			{"role": "user", "content": last},
		]
		resp = self.brain.chat_raw(chat_msgs, max_tokens=60)
		answer = self._sanitize(resp)
		if not answer:
			return "Sure thing!"
		if self._is_refusal(answer):
			if self._is_question(last):
				recovered = self._try_search_recovery(last)
				if recovered:
					return recovered
			return "Sure thing!"
		return answer

	# ── input normalization ──────────────────────────────────────

	_Q_SIGNALS = ("what", "when", "where", "who", "how", "why", "tell", "about")
	_Q_STARTS = frozenset((
		"what", "when", "where", "who", "how", "why",
		"is", "are", "can", "do", "did", "will", "tell", "more",
	))
	_REACTION_STARTERS = frozenset((
		"nice", "cool", "wow", "ok", "okay", "sure", "thanks", "thank",
		"sweet", "great", "awesome", "alright", "haha", "lol", "oh", "ah",
		"uh", "yep", "yeah", "nah", "whoa", "dope", "sick", "dang",
	))

	def _is_question(self, message: str) -> bool:
		"""True if the message is asking something, not just reacting."""
		if "?" in message:
			return True
		first = message.split()[0].lower().rstrip("',!.") if message.split() else ""
		base = first.split("'")[0] if "'" in first else first
		return base in self._Q_STARTS

	def _has_factual_signal(self, message: str) -> bool:
		"""True if the message has a named entity AND a question-like word.

		Catches 'Can you tell me about Artemis 2' but not 'Yo what's up',
		'Uhh I just meant with you', or 'what's your favorite food'.
		"""
		lower = message.lower()
		if "your " in lower or "you're " in lower:
			return False
		words = message.split()
		has_entity = any(
			w[0].isupper() and i > 0
			for i, w in enumerate(words)
			if len(w) > 1
		)
		if not has_entity:
			return False
		return any(
			any(w.lower().startswith(sig) for sig in self._Q_SIGNALS)
			for w in words
		)

	def _extract_core_question(self, message: str) -> str:
		"""Extract the last substantive clause from a multi-sentence message.

		Splits on sentence boundaries (. ! ? ,) to strip casual prefixes that
		confuse the classifier.
		'nice, tell me about Artemis II' → 'tell me about Artemis II'
		'thanks for asking. What's the deal with Artemis II' → 'What's the deal with Artemis II'
		'you doing good? What about Artemis' → 'What about Artemis'
		"""
		# Comma after a short casual prefix ("nice, tell me…" / "ok cool, what about…")
		# Only split when the prefix is ≤ 3 words to avoid breaking compound sentences
		# like "We've met before, we've had multiple conversations now".
		parts = re.split(r",\s+(?=[a-z])", message)
		if len(parts) > 1 and len(parts[0].split()) <= 3:
			for p in reversed(parts):
				stripped = p.strip()
				if len(stripped) > 3:
					return stripped
		# Sentence boundaries: ". " or "! " followed by uppercase
		parts = re.split(r"[.!]\s+(?=[A-Z])", message)
		if len(parts) > 1:
			for p in reversed(parts):
				stripped = p.strip()
				if len(stripped) > 3:
					return stripped
		# Question-mark boundaries
		parts = message.split("?")
		if len(parts) > 1:
			for p in reversed(parts):
				stripped = p.strip()
				if len(stripped) > 3:
					return stripped
		return message

	def _extract_topic_name(self, query: str) -> str:
		"""Distill a search query down to its core entity/topic.

		'tell me about Artemis II' → 'Artemis II'
		'global population'        → 'global population'
		"""
		words = query.split()
		proper = [
			w for i, w in enumerate(words)
			if len(w) > 1 and w[0].isupper() and i > 0
		]
		if proper:
			return " ".join(proper)
		stripped = re.sub(
			r"^(?:tell me about |what(?:'s| is) (?:the )?|"
			r"who is |when (?:is|did|was) )",
			"", query, flags=re.I,
		).strip()
		return stripped or query

	def _gather_prior_facts(self, topic: str, messages: list[dict]) -> str:
		"""Find assistant messages about *topic* already in the conversation."""
		if not topic:
			return ""
		keywords = {w.lower() for w in topic.split() if len(w) > 2}
		if not keywords:
			return ""
		facts: list[str] = []
		for m in messages:
			if m.get("role") != "assistant":
				continue
			content = str(m.get("content", "")).strip()
			if not content:
				continue
			lower = content.lower()
			if any(kw in lower for kw in keywords):
				facts.append(content[:200])
		return "\n".join(facts[-3:])

	def _resolve_pronouns(self, query: str) -> str:
		"""If a short query has unresolved pronouns, prepend the active topic."""
		if (
			self._search_topic
			and len(query.split()) < 7
			and self._PRONOUN_RE.search(query)
		):
			return f"{self._search_topic} {query}"
		return query

	# ── helpers ──────────────────────────────────────────────────

	def _last_user_msg(self, messages: list[dict]) -> str:
		for m in reversed(messages):
			if m.get("role") == "user":
				return str(m.get("content", "")).strip()
		return ""

	def _sanitize(self, text: str, limit: int = 400) -> str:
		clean = (text or "").strip()
		clean = self._strip_json(clean)
		clean = re.sub(r"https?://\S+|www\.\S+|//duckduckgo\.com/\S+", "", clean)
		clean = re.sub(
			r"(?i)\b(according to|based on|from|in) the "
			r"(search results?|provided (information|data))[,.]?\s*",
			"",
			clean,
		)
		clean = re.sub(r"\s{2,}", " ", clean).strip()
		if len(clean) > limit:
			clean = self._truncate_at_sentence(clean, limit)
		return clean

	def _truncate_at_sentence(self, text: str, limit: int) -> str:
		endings = [m.end() for m in re.finditer(r"[.!?](?:\s|$)", text[: limit + 1])]
		if endings:
			return text[: endings[-1]].strip()
		cut = text[:limit].rsplit(" ", 1)[0]
		return cut.rstrip(".,;:—-") + "."

	def _strip_json(self, text: str) -> str:
		clean = (text or "").strip()
		if clean.startswith("{") and clean.endswith("}"):
			try:
				obj = json.loads(clean)
				if isinstance(obj, dict):
					return str(
						obj.get("text", obj.get("answer", obj.get("content", clean)))
					).strip()
			except json.JSONDecodeError:
				pass
		return clean
