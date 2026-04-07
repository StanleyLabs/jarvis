from __future__ import annotations

"""Built-in tools Jarvis can call during agent loops."""

import ast
import datetime as dt
import html
import json
import math
import operator
import re
import urllib.parse
import urllib.request


class ToolError(Exception):
	"""Raised when a tool call fails due to invalid input or runtime issues."""


class ToolRegistry:
	"""Simple registry and executor for built-in agent tools."""

	def __init__(self, config: dict | None = None):
		config = config or {}
		self.enabled = bool(config.get("enabled", True))
		self.web_search_enabled = bool(config.get("web_search", True))
		self.math_enabled = bool(config.get("math", True))
		self.time_enabled = bool(config.get("time", True))

	def describe_tools(self) -> str:
		"""Returns compact tool docs injected into the agent prompt."""
		if not self.enabled:
			return "Tools are globally disabled."

		lines = ["Available tools:"]
		if self.web_search_enabled:
			lines.append("- web_search(query): Search the web for current/public facts.")
		if self.math_enabled:
			lines.append("- math_eval(expression): Evaluate arithmetic safely.")
		if self.time_enabled:
			lines.append("- get_time(): Get current local date/time.")
		if len(lines) == 1:
			lines.append("- (no tools enabled)")
		return "\n".join(lines)

	def run(self, name: str, tool_input: str) -> str:
		"""Execute a named tool and return a compact text result."""
		if not self.enabled:
			raise ToolError("tools are disabled")

		name = (name or "").strip()
		if name == "web_search":
			if not self.web_search_enabled:
				raise ToolError("web_search is disabled")
			return self._web_search(tool_input)
		if name == "math_eval":
			if not self.math_enabled:
				raise ToolError("math_eval is disabled")
			return self._math_eval(tool_input)
		if name == "get_time":
			if not self.time_enabled:
				raise ToolError("get_time is disabled")
			return self._get_time()
		raise ToolError(f"unknown tool: {name}")

	def _web_search(self, query: str) -> str:
		query = (query or "").strip()
		if not query:
			raise ToolError("web_search requires a non-empty query")

		# HTML scraping gives fresher, more detailed results for current events
		html_lines = self._web_search_html(query)
		if html_lines:
			return "\n".join(html_lines)

		# Fall back to instant answer API for encyclopedic/factual queries
		params = urllib.parse.urlencode(
			{
				"q": query,
				"format": "json",
				"no_html": "1",
				"no_redirect": "1",
				"skip_disambig": "1",
			}
		)
		url = f"https://api.duckduckgo.com/?{params}"
		req = urllib.request.Request(
			url,
			headers={"User-Agent": "JarvisLocalAgent/1.0"},
		)

		try:
			with urllib.request.urlopen(req, timeout=8) as resp:
				payload = json.loads(resp.read().decode("utf-8"))
		except Exception as e:
			raise ToolError(f"web request failed: {e}") from e

		lines: list[str] = []
		abstract = (payload.get("AbstractText") or "").strip()
		if abstract:
			lines.append(f"Summary: {self._clip(abstract, 400)}")

		related = payload.get("RelatedTopics") or []
		collected: list[dict] = []
		for item in related:
			if isinstance(item, dict) and item.get("Text"):
				collected.append(item)
			elif isinstance(item, dict) and isinstance(item.get("Topics"), list):
				for nested in item["Topics"]:
					if isinstance(nested, dict) and nested.get("Text"):
						collected.append(nested)
			if len(collected) >= 3:
				break

		for item in collected[:3]:
			text = (item.get("Text") or "").strip()
			if text:
				lines.append(f"- {self._clip(text, 400)}")

		if not lines:
			return "No search results found."
		return "\n".join(lines)

	def _web_search_html(self, query: str) -> list[str]:
		"""Fallback parser for DuckDuckGo HTML results page."""
		url = f"https://duckduckgo.com/html/?{urllib.parse.urlencode({'q': query})}"
		req = urllib.request.Request(
			url,
			headers={"User-Agent": "JarvisLocalAgent/1.0"},
		)
		try:
			with urllib.request.urlopen(req, timeout=8) as resp:
				page = resp.read().decode("utf-8", errors="ignore")
		except Exception:
			return []

		pattern = re.compile(
			r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>(.*?)'
			r'(?=<a[^>]*class="result__a"|$)',
			re.DOTALL,
		)
		results = []
		for match in pattern.finditer(page):
			title = self._clean_html(match.group(2))
			block = match.group(3)
			snippet_match = re.search(
				r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
				block,
				re.DOTALL,
			)
			if not snippet_match:
				snippet_match = re.search(
					r'<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
					block,
					re.DOTALL,
				)
			snippet = self._clean_html(snippet_match.group(1)) if snippet_match else ""
			if title:
				if snippet:
					results.append(
						f"- {self._clip(title, 150)} — {self._clip(snippet, 400)}"
					)
				else:
					results.append(f"- {self._clip(title, 200)}")
			if len(results) >= 3:
				break
		return results

	def _clean_html(self, raw: str) -> str:
		text = re.sub(r"<[^>]+>", " ", raw or "")
		text = html.unescape(text)
		text = re.sub(r"\s+", " ", text).strip()
		return text

	def _clip(self, text: str, limit: int) -> str:
		if len(text) <= limit:
			return text
		return text[: max(0, limit - 1)].rstrip() + "..."

	def _math_eval(self, expression: str) -> str:
		expression = (expression or "").strip()
		if not expression:
			raise ToolError("math_eval requires a non-empty expression")

		try:
			tree = ast.parse(expression, mode="eval")
			value = self._safe_eval(tree.body)
		except ToolError:
			raise
		except Exception as e:
			raise ToolError(f"invalid expression: {e}") from e
		return str(value)

	def _safe_eval(self, node):
		bin_ops = {
			ast.Add: operator.add,
			ast.Sub: operator.sub,
			ast.Mult: operator.mul,
			ast.Div: operator.truediv,
			ast.FloorDiv: operator.floordiv,
			ast.Mod: operator.mod,
			ast.Pow: operator.pow,
		}
		unary_ops = {
			ast.UAdd: operator.pos,
			ast.USub: operator.neg,
		}
		allowed_names = {
			"pi": math.pi,
			"e": math.e,
			"tau": math.tau,
		}
		allowed_funcs = {
			"sqrt": math.sqrt,
			"sin": math.sin,
			"cos": math.cos,
			"tan": math.tan,
			"log": math.log,
			"log10": math.log10,
			"exp": math.exp,
			"abs": abs,
			"round": round,
		}

		if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
			return node.value
		if isinstance(node, ast.BinOp) and type(node.op) in bin_ops:
			return bin_ops[type(node.op)](self._safe_eval(node.left), self._safe_eval(node.right))
		if isinstance(node, ast.UnaryOp) and type(node.op) in unary_ops:
			return unary_ops[type(node.op)](self._safe_eval(node.operand))
		if isinstance(node, ast.Name) and node.id in allowed_names:
			return allowed_names[node.id]
		if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
			fn = allowed_funcs.get(node.func.id)
			if not fn:
				raise ToolError(f"function not allowed: {node.func.id}")
			args = [self._safe_eval(arg) for arg in node.args]
			return fn(*args)
		raise ToolError("expression contains unsupported syntax")

	def _get_time(self) -> str:
		now = dt.datetime.now().astimezone()
		return now.strftime("%Y-%m-%d %H:%M:%S %Z")
