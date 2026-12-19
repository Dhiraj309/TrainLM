"""Sandboxed Python subprocess executor and pluggable web search adapters."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import re
import subprocess
import sys
from typing import Any, Protocol
import urllib.parse
import urllib.request


@dataclass(frozen=True, slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    tool: str
    query: str
    output: str
    ok: bool
    timed_out: bool = False
    error: str | None = None
    traceback: str | None = None


class SearchBackend(Protocol):
    def search(
        self,
        query: str,
        *,
        max_results: int = 3,
        timeout_s: float = 5.0,
    ) -> list[SearchResult]: ...


def format_bounded_traceback(
    stderr: str,
    *,
    max_lines: int = 40,
    max_chars: int = 2000,
) -> str:
    """Keep the trailing ``max_lines`` / ``max_chars`` of a Python traceback (preserves exception + assertion line)."""
    cleaned = stderr.strip()
    if not cleaned:
        return ""
    lines = cleaned.splitlines()
    if len(lines) > max_lines:
        lines = ["..."] + lines[-max_lines:]
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        # Preserve the tail so the exception type and assertion line are never dropped.
        tail = joined[-(max_chars - 4) :] if max_chars > 4 else joined[-max_chars:]
        return f"...\n{tail.lstrip()}"
    return joined


def format_search_results(
    results: Sequence[SearchResult],
    *,
    max_chars: int = 1200,
) -> str:
    """Format search snippets deterministically for ``<|tool_out|>`` injection."""
    if not results:
        return "No relevant search results found."
    lines: list[str] = []
    for idx, res in enumerate(results, start=1):
        title = " ".join(str(res.title).split()).strip()
        snippet = " ".join(str(res.snippet).split()).strip()
        url = str(res.url).strip()
        entry = f"[{idx}] {title}: {snippet}" if title else f"[{idx}] {snippet}"
        if url:
            entry = f"{entry} ({url})"
        lines.append(entry)
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        return joined[: max(0, max_chars - 3)].rstrip() + "..."
    return joined


class MockSearchBackend:
    """Deterministic in-memory search backend for offline CI and 100-Q evaluation."""

    def __init__(
        self,
        fixtures: Mapping[str, Sequence[Mapping[str, str] | SearchResult]] | None = None,
        *,
        default_results: Sequence[Mapping[str, str] | SearchResult] = (),
    ) -> None:
        self._fixtures: dict[str, list[SearchResult]] = {}
        if fixtures:
            for key, items in fixtures.items():
                self._fixtures[self._normalize(key)] = [self._coerce(item) for item in items]
        self._default = [self._coerce(item) for item in default_results]

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

    @staticmethod
    def _coerce(item: Mapping[str, str] | SearchResult) -> SearchResult:
        if isinstance(item, SearchResult):
            return item
        return SearchResult(
            title=str(item.get("title", "")),
            url=str(item.get("url", "")),
            snippet=str(item.get("snippet", "")),
        )

    def search(
        self,
        query: str,
        *,
        max_results: int = 3,
        timeout_s: float = 5.0,
    ) -> list[SearchResult]:
        del timeout_s
        norm = self._normalize(query)
        if norm in self._fixtures:
            return self._fixtures[norm][:max_results]
        query_tokens = set(norm.split())
        if query_tokens and self._fixtures:
            best_key = None
            best_score = 0.0
            for key in self._fixtures:
                key_tokens = set(key.split())
                if not key_tokens:
                    continue
                overlap = len(query_tokens & key_tokens) / max(len(query_tokens | key_tokens), 1)
                if overlap > best_score:
                    best_score = overlap
                    best_key = key
            if best_key is not None and best_score >= 0.25:
                return self._fixtures[best_key][:max_results]
        return list(self._default[:max_results])


class SearXNGSearchBackend:
    """HTTP JSON adapter for a local or private SearXNG instance (stdlib only)."""

    def __init__(self, base_url: str = "http://localhost:8080") -> None:
        self.base_url = base_url.rstrip("/")

    def search(
        self,
        query: str,
        *,
        max_results: int = 3,
        timeout_s: float = 5.0,
    ) -> list[SearchResult]:
        params = urllib.parse.urlencode({"q": query, "format": "json"})
        req = urllib.request.Request(
            f"{self.base_url}/search?{params}",
            headers={"User-Agent": "TrainLM-QnA/1.0"},
        )
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        items = payload.get("results", []) if isinstance(payload, dict) else []
        results: list[SearchResult] = []
        for item in items[:max_results]:
            if not isinstance(item, Mapping):
                continue
            results.append(
                SearchResult(
                    title=str(item.get("title", "")),
                    url=str(item.get("url", "")),
                    snippet=str(item.get("content", item.get("snippet", ""))),
                )
            )
        return results


class SearchRateLimitError(RuntimeError):
    """Raised when a live search backend hits rate limiting."""


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "timeout" in name or "timed out" in msg or "timeout" in msg


def _is_ratelimit_exception(exc: BaseException) -> bool:
    if isinstance(exc, SearchRateLimitError):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "ratelimit" in name
        or "rate_limit" in name
        or "ratelimit" in msg
        or "rate limit" in msg
        or "429" in msg
        or "202 ratelimit" in msg
    )


class DuckDuckGoSearchBackend:
    """Live DuckDuckGo search adapter via ``from ddgs import DDGS`` (or legacy fallback)."""

    @staticmethod
    def _resolve_ddgs_class() -> type[Any] | None:
        try:
            from ddgs import DDGS

            return DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS

                return DDGS
            except ImportError:
                return None

    @staticmethod
    def _instant_answer_fallback(
        query: str,
        *,
        max_results: int,
        timeout_s: float,
    ) -> list[SearchResult]:
        params = urllib.parse.urlencode(
            {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
        )
        req = urllib.request.Request(
            f"https://api.duckduckgo.com/?{params}",
            headers={"User-Agent": "TrainLM-QnA/1.0"},
        )
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        results: list[SearchResult] = []
        abstract = str(payload.get("AbstractText", "")).strip()
        if abstract:
            results.append(
                SearchResult(
                    title=str(payload.get("Heading", query)),
                    url=str(payload.get("AbstractURL", "")),
                    snippet=abstract,
                )
            )
        for topic in payload.get("RelatedTopics", []):
            if len(results) >= max_results:
                break
            if isinstance(topic, Mapping) and topic.get("Text"):
                results.append(
                    SearchResult(
                        title=query,
                        url=str(topic.get("FirstURL", "")),
                        snippet=str(topic.get("Text", "")),
                    )
                )
        return results[:max_results]

    def search(
        self,
        query: str,
        *,
        max_results: int = 3,
        timeout_s: float = 5.0,
    ) -> list[SearchResult]:
        ddgs_cls = self._resolve_ddgs_class()
        if ddgs_cls is not None:
            try:
                try:
                    client = ddgs_cls(timeout=float(timeout_s))
                except TypeError:
                    client = ddgs_cls()
                if hasattr(client, "__enter__") and hasattr(client, "__exit__"):
                    with client as active:
                        rows = list(active.text(query, max_results=int(max_results)) or ())
                else:
                    rows = list(client.text(query, max_results=int(max_results)) or ())
                return [
                    SearchResult(
                        title=str(row.get("title", "")),
                        url=str(row.get("href", row.get("url", ""))),
                        snippet=str(row.get("body", row.get("snippet", ""))),
                    )
                    for row in rows[: int(max_results)]
                ]
            except Exception as exc:
                if _is_timeout_exception(exc):
                    raise TimeoutError(f"DuckDuckGo search timed out: {exc}") from exc
                if _is_ratelimit_exception(exc):
                    try:
                        fallback = self._instant_answer_fallback(
                            query, max_results=max_results, timeout_s=timeout_s
                        )
                        if fallback:
                            return fallback
                    except Exception:
                        pass
                    raise SearchRateLimitError(
                        f"DuckDuckGo search rate-limited: {exc}"
                    ) from exc
                raise

        try:
            return self._instant_answer_fallback(
                query, max_results=max_results, timeout_s=timeout_s
            )
        except Exception as exc:
            if _is_timeout_exception(exc):
                raise TimeoutError(f"DuckDuckGo search timed out: {exc}") from exc
            if _is_ratelimit_exception(exc):
                raise SearchRateLimitError(
                    f"DuckDuckGo search rate-limited: {exc}"
                ) from exc
            raise


_PYTHON_SANDBOX_DRIVER = r"""
import ast
import math
import sys

try:
    import resource
except Exception:
    resource = None

_ALLOWED_MODULES = {
    "collections",
    "datetime",
    "decimal",
    "fractions",
    "functools",
    "itertools",
    "json",
    "math",
    "re",
    "statistics",
    "string",
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are disabled in sandbox.")
    root = str(name).split(".", 1)[0]
    if root not in _ALLOWED_MODULES:
        raise ImportError(f"Module {name!r} is not allowed in sandbox.")
    return __import__(name, globals, locals, fromlist, level)

_SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bin": bin,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
    "__import__": _safe_import,
}

def _apply_limits(memory_mb, cpu_seconds):
    if resource is None:
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        target = int(cpu_seconds)
        if hard == resource.RLIM_INFINITY or target <= hard:
            resource.setrlimit(resource.RLIMIT_CPU, (target, target if hard == resource.RLIM_INFINITY else hard))
    except Exception:
        pass
    try:
        mem_bytes = int(memory_mb) * 1024 * 1024
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard == resource.RLIM_INFINITY or mem_bytes <= hard:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes if hard == resource.RLIM_INFINITY else hard))
    except Exception:
        pass

def _validate_ast(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"Access to private/dunder attribute {node.attr!r} is disabled.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Access to dunder name {node.id!r} is disabled.")

def _main():
    memory_mb = int(sys.argv[1])
    cpu_seconds = int(sys.argv[2])
    _apply_limits(memory_mb, cpu_seconds)
    code = sys.stdin.read()
    tree = ast.parse(code, filename="<sandbox>", mode="exec")
    _validate_ast(tree)
    env = {"__builtins__": _SAFE_BUILTINS, "math": math}
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        if len(tree.body) > 1:
            prefix = ast.Module(body=tree.body[:-1], type_ignores=[])
            exec(compile(prefix, "<sandbox>", "exec"), env, env)
        expr = ast.Expression(body=tree.body[-1].value)
        result = eval(compile(expr, "<sandbox>", "eval"), env, env)
        if result is not None:
            print(repr(result))
    else:
        compiled = compile(tree, "<sandbox>", "exec")
        exec(compiled, env, env)

if __name__ == "__main__":
    _main()
"""


def execute_python_sandbox(
    code: str,
    *,
    timeout_s: float = 3.0,
    memory_mb: int = 512,
    max_output_chars: int = 1200,
) -> ToolExecutionResult:
    """Execute Python snippet in an isolated subprocess with restricted builtins & limits."""
    snippet = str(code).strip()
    if not snippet:
        return ToolExecutionResult(
            tool="python",
            query=snippet,
            output="Sandbox error: empty Python snippet.",
            ok=False,
            error="empty_code",
        )
    cpu_seconds = max(1, math.ceil(float(timeout_s)))
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONNOUSERSITE": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _PYTHON_SANDBOX_DRIVER,
                str(int(memory_mb)),
                str(cpu_seconds),
            ],
            input=snippet,
            text=True,
            capture_output=True,
            timeout=float(timeout_s),
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ToolExecutionResult(
            tool="python",
            query=snippet,
            output=f"Sandbox timeout after {timeout_s:.1f}s.",
            ok=False,
            timed_out=True,
            error="timeout",
        )

    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    if proc.returncode != 0:
        err_msg = stderr.splitlines()[-1] if stderr else f"Exit code {proc.returncode}"
        bounded_tb = format_bounded_traceback(stderr) if stderr else err_msg
        display_limit = max(int(max_output_chars), 2000)
        display_tb = bounded_tb if len(bounded_tb) <= display_limit else ("...\n" + bounded_tb[-(display_limit - 4):])
        return ToolExecutionResult(
            tool="python",
            query=snippet,
            output=f"Sandbox error:\n{display_tb}",
            ok=False,
            error=err_msg,
            traceback=bounded_tb,
        )

    text = stdout if stdout else "(no output)"
    if len(text) > max_output_chars:
        text = text[: max(0, max_output_chars - 3)].rstrip() + "..."
    return ToolExecutionResult(tool="python", query=snippet, output=text, ok=True)


def execute_search_tool(
    query: str,
    *,
    backend: SearchBackend | None = None,
    max_results: int = 3,
    timeout_s: float = 5.0,
    max_output_chars: int = 1200,
) -> ToolExecutionResult:
    """Execute a web search query through the configured SearchBackend."""
    cleaned = " ".join(str(query).split()).strip()
    if not cleaned:
        return ToolExecutionResult(
            tool="search",
            query=cleaned,
            output="Search error: empty query.",
            ok=False,
            error="empty_query",
        )
    active_backend: SearchBackend = (
        backend if backend is not None else DuckDuckGoSearchBackend()
    )
    try:
        results = active_backend.search(
            cleaned,
            max_results=max_results,
            timeout_s=timeout_s,
        )
        formatted = format_search_results(results, max_chars=max_output_chars)
        return ToolExecutionResult(
            tool="search",
            query=cleaned,
            output=formatted,
            ok=True,
        )
    except Exception as exc:
        timed_out = _is_timeout_exception(exc)
        return ToolExecutionResult(
            tool="search",
            query=cleaned,
            output=f"Search error: {exc}",
            ok=False,
            timed_out=timed_out,
            error=str(exc),
        )


__all__ = [
    "DuckDuckGoSearchBackend",
    "MockSearchBackend",
    "SearchBackend",
    "SearchRateLimitError",
    "SearchResult",
    "SearXNGSearchBackend",
    "ToolExecutionResult",
    "execute_python_sandbox",
    "execute_search_tool",
    "format_search_results",
]
