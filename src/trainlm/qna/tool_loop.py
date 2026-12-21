"""Static KV-cache stop-token tool-loop inference runtime for Q&A."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Literal

from .tokenizer import (
    ASSISTANT_TOKEN,
    END_TOKEN,
    EOS_TOKEN,
    PYTHON_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    SEARCH_CLOSE_TOKEN,
    SEARCH_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    USER_TOKEN,
)
from .tools import (
    SearchBackend,
    ToolExecutionResult,
    execute_python_sandbox,
    execute_search_tool,
)

ChatFormat = Literal["trainlm", "olmoe_native", "qwen3_coder_xml"]
_VALID_CHAT_FORMATS: tuple[str, ...] = ("trainlm", "olmoe_native", "qwen3_coder_xml")
_OLMOE_EOS_TOKEN = "<|endoftext|>"
_QWEN_IM_START = "<|im_start|>"
_QWEN_IM_END = "<|im_end|>"
_XML_TOOL_CALL_OPEN = "<tool_call>"
_XML_TOOL_CALL_CLOSE = "</tool_call>"
_XML_TOOL_RESP_OPEN = "<tool_response>"
_XML_TOOL_RESP_CLOSE = "</tool_response>"
_OLMOE_TOOL_OUT_OPEN = "<tool_output>"
_OLMOE_TOOL_OUT_CLOSE = "</tool_output>"

_XML_FUNC_RE = re.compile(
    r"<function\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)(?:</function>|$)",
    re.DOTALL,
)
_XML_PARAM_RE = re.compile(
    r"<parameter\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</parameter>",
    re.DOTALL,
)


def _validate_chat_format(chat_format: str) -> ChatFormat:
    if chat_format not in _VALID_CHAT_FORMATS:
        raise ValueError(
            f"Unsupported chat_format={chat_format!r}; expected one of {_VALID_CHAT_FORMATS}."
        )
    return chat_format  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class ToolCallEvent:
    hop: int
    tool: str
    query: str
    output: str
    ok: bool
    timed_out: bool = False


@dataclass(frozen=True, slots=True)
class ToolLoopTrace:
    prompt: str
    answer: str
    raw_assistant_text: str
    events: tuple[ToolCallEvent, ...] = field(default_factory=tuple)
    tool_hops: int = 0
    generated_tokens: int = 0
    stopped_reason: str = "end_token"
    prompt_token_ids: tuple[int, ...] = field(default_factory=tuple)
    response_token_ids: tuple[int, ...] = field(default_factory=tuple)
    response_loss_mask: tuple[int, ...] = field(default_factory=tuple)


def _encode_special_or_text(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]


def _token_id_or_none(tokenizer: Any, token: str) -> int | None:
    vocab = tokenizer.get_vocab()
    if token in vocab:
        return int(vocab[token])
    return None


def format_qna_prompt(
    prompt: str,
    *,
    chat_format: ChatFormat = "trainlm",
    tokenizer: Any | None = None,
) -> str:
    """Wrap a user question in the selected chat format's turn delimiters."""
    fmt = _validate_chat_format(chat_format)
    if fmt == "trainlm":
        return f"{USER_TOKEN}{prompt}{END_TOKEN}{ASSISTANT_TOKEN}"
    if fmt == "olmoe_native":
        return f"{_OLMOE_EOS_TOKEN}{USER_TOKEN}\n{prompt}\n{ASSISTANT_TOKEN}\n"
    # qwen3_coder_xml
    if (
        tokenizer is not None
        and callable(getattr(tokenizer, "apply_chat_template", None))
        and getattr(tokenizer, "chat_template", None)
    ):
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered:
                return rendered
        except Exception:
            pass
    return f"{_QWEN_IM_START}user\n{prompt}{_QWEN_IM_END}\n{_QWEN_IM_START}assistant\n"


def extract_final_answer(
    raw_assistant_text: str,
    *,
    chat_format: ChatFormat = "trainlm",
) -> str:
    """Extract the final grounded answer text after the last tool output block."""
    fmt = _validate_chat_format(chat_format)
    text = raw_assistant_text
    if fmt == "trainlm":
        if TOOL_OUT_CLOSE_TOKEN in text:
            text = text.rsplit(TOOL_OUT_CLOSE_TOKEN, 1)[-1]
        for marker in (END_TOKEN, EOS_TOKEN):
            if marker in text:
                text = text.split(marker, 1)[0]
        return text.strip()

    if fmt == "olmoe_native":
        for close_tag in (_OLMOE_TOOL_OUT_CLOSE, TOOL_OUT_CLOSE_TOKEN):
            if close_tag in text:
                text = text.rsplit(close_tag, 1)[-1]
        for marker in (_OLMOE_EOS_TOKEN, END_TOKEN, EOS_TOKEN):
            if marker in text:
                text = text.split(marker, 1)[0]
        return text.strip()

    # qwen3_coder_xml
    if _XML_TOOL_RESP_CLOSE in text:
        text = text.rsplit(_XML_TOOL_RESP_CLOSE, 1)[-1]
        asst_hdr = f"{_QWEN_IM_START}assistant\n"
        if asst_hdr in text:
            text = text.rsplit(asst_hdr, 1)[-1]
        elif f"{_QWEN_IM_START}assistant" in text:
            text = text.rsplit(f"{_QWEN_IM_START}assistant", 1)[-1]
    elif TOOL_OUT_CLOSE_TOKEN in text:
        text = text.rsplit(TOOL_OUT_CLOSE_TOKEN, 1)[-1]
    for marker in (_QWEN_IM_END, _OLMOE_EOS_TOKEN, END_TOKEN, EOS_TOKEN):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


def _extract_latest_tag_payload(text: str, open_tag: str, close_tag: str) -> str | None:
    close_idx = text.rfind(close_tag)
    if close_idx == -1:
        return None
    open_idx = text.rfind(open_tag, 0, close_idx)
    if open_idx == -1:
        return None
    return text[open_idx + len(open_tag) : close_idx].strip()


def _parse_xml_tool_call(payload: str) -> tuple[str | None, str]:
    """Parse a Qwen3-Coder XML (or JSON fallback) ``<tool_call>`` payload into ``(tool, arg)``."""
    stripped = payload.strip()
    if not stripped:
        return None, ""

    def _map_tool_name(name: str) -> str | None:
        low = name.strip().lower()
        if any(tok in low for tok in ("python", "code", "exec", "repl", "calc")):
            return "python"
        if any(tok in low for tok in ("search", "web", "lookup", "browse")):
            return "search"
        return None

    m_func = _XML_FUNC_RE.search(stripped)
    if m_func is not None:
        tool = _map_tool_name(m_func.group(1))
        body = m_func.group(2)
        params = _XML_PARAM_RE.findall(body)
        if params:
            # Prefer code/query/command/input parameter, otherwise first parameter value.
            by_name = {k.strip().lower(): v.strip() for k, v in params}
            for pref in ("code", "query", "script", "command", "input", "q"):
                if pref in by_name:
                    return tool, by_name[pref]
            return tool, params[0][1].strip()
        return tool, body.strip()

    # JSON-style tool_call fallback: {"name": "python", "arguments": {"code": "..."}}
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                tool = _map_tool_name(str(obj.get("name", "")))
                args = obj.get("arguments", obj.get("parameters", ""))
                if isinstance(args, dict):
                    for pref in ("code", "query", "script", "command", "input", "q"):
                        if pref in args:
                            return tool, str(args[pref]).strip()
                    if args:
                        return tool, str(next(iter(args.values()))).strip()
                return tool, str(args).strip()
        except Exception:
            pass

    return None, stripped


def _select_next_token(logits: Any, *, temperature: float = 0.0) -> int:
    import torch

    step_logits = logits[:, -1, :]
    if temperature <= 0.0:
        return int(torch.argmax(step_logits, dim=-1).item())
    probs = torch.softmax(step_logits.float() / float(temperature), dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def _maybe_compile_decode_model(model: Any) -> Any:
    import torch

    if not isinstance(model, torch.nn.Module):
        return model
    compile_fn = getattr(torch, "compile", None)
    if not callable(compile_fn):
        return model
    try:
        dev_type = "cpu"
        for p in model.parameters():
            dev_type = getattr(p.device, "type", "cpu")
            break
        mode = "reduce-overhead" if dev_type == "cuda" else "default"
        return compile_fn(model, mode=mode)
    except Exception:
        return model


class ToolLoopRunner:
    """Incremental KV-cached decode loop with stop-token tool execution across chat formats."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        search_backend: SearchBackend | None = None,
        max_new_tokens: int = 256,
        max_tool_hops: int = 4,
        max_cache_len: int | None = None,
        temperature: float = 0.0,
        python_timeout_s: float = 3.0,
        search_timeout_s: float = 5.0,
        search_max_results: int = 3,
        compile_decode: bool = False,
        chat_format: ChatFormat = "trainlm",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.search_backend = search_backend
        self.max_new_tokens = int(max_new_tokens)
        self.max_tool_hops = int(max_tool_hops)
        self.max_cache_len = max_cache_len
        self.temperature = float(temperature)
        self.python_timeout_s = float(python_timeout_s)
        self.search_timeout_s = float(search_timeout_s)
        self.search_max_results = int(search_max_results)
        self.compile_decode = bool(compile_decode)
        self.chat_format: ChatFormat = _validate_chat_format(chat_format)
        self._decode_model = (
            _maybe_compile_decode_model(model) if self.compile_decode else model
        )

    def _model_device(self) -> Any:
        import torch

        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _model_dtype(self) -> Any:
        import torch

        try:
            for p in self.model.parameters():
                if torch.is_floating_point(p):
                    return p.dtype
        except StopIteration:
            pass
        return torch.float32

    def _format_tool_injection(self, output: str) -> str:
        if self.chat_format == "trainlm":
            return f"{TOOL_OUT_OPEN_TOKEN}{output}{TOOL_OUT_CLOSE_TOKEN}"
        if self.chat_format == "olmoe_native":
            return f"\n{_OLMOE_TOOL_OUT_OPEN}\n{output}\n{_OLMOE_TOOL_OUT_CLOSE}\n"
        # qwen3_coder_xml
        return (
            f"{_QWEN_IM_END}\n{_QWEN_IM_START}user\n"
            f"{_XML_TOOL_RESP_OPEN}\n{output}\n{_XML_TOOL_RESP_CLOSE}"
            f"{_QWEN_IM_END}\n{_QWEN_IM_START}assistant\n"
        )

    def run(
        self,
        prompt: str,
        *,
        search_backend: SearchBackend | None = None,
        max_new_tokens: int | None = None,
        max_tool_hops: int | None = None,
    ) -> ToolLoopTrace:
        """Generate an assistant response, executing tool calls mid-stream with KV cache."""
        import torch

        active_search = search_backend if search_backend is not None else self.search_backend
        token_budget = int(max_new_tokens if max_new_tokens is not None else self.max_new_tokens)
        hop_budget = int(max_tool_hops if max_tool_hops is not None else self.max_tool_hops)

        cfg = getattr(self.model, "config", None)
        cfg_max_len = int(getattr(cfg, "max_position_embeddings", 2048) or 2048)
        prompt_text = format_qna_prompt(
            prompt, chat_format=self.chat_format, tokenizer=self.tokenizer
        )
        prompt_ids = _encode_special_or_text(self.tokenizer, prompt_text)
        if not prompt_ids:
            raise ValueError("Formatted prompt produced empty token sequence.")

        resolved_cache_len = int(
            self.max_cache_len
            if self.max_cache_len is not None
            else min(cfg_max_len, len(prompt_ids) + token_budget + 512)
        )
        if len(prompt_ids) >= resolved_cache_len:
            raise ValueError(
                f"Prompt length {len(prompt_ids)} meets or exceeds cache capacity {resolved_cache_len}."
            )

        device = self._model_device()
        dtype = self._model_dtype()
        was_training = getattr(self.model, "training", False)
        if hasattr(self.model, "eval"):
            self.model.eval()

        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if self.chat_format == "trainlm":
            end_id = _token_id_or_none(self.tokenizer, END_TOKEN)
            stop_suffixes: tuple[str, ...] = ()
        elif self.chat_format == "olmoe_native":
            end_id = _token_id_or_none(self.tokenizer, _OLMOE_EOS_TOKEN)
            stop_suffixes = (_OLMOE_EOS_TOKEN,)
        else:
            end_id = _token_id_or_none(self.tokenizer, _QWEN_IM_END)
            stop_suffixes = (_QWEN_IM_END, _OLMOE_EOS_TOKEN)

        search_close_id = _token_id_or_none(self.tokenizer, SEARCH_CLOSE_TOKEN)
        python_close_id = _token_id_or_none(self.tokenizer, PYTHON_CLOSE_TOKEN)
        xml_tool_close_id = (
            _token_id_or_none(self.tokenizer, _XML_TOOL_CALL_CLOSE)
            if self.chat_format != "trainlm"
            else None
        )

        cache = None
        if hasattr(self.model, "allocate_kv_cache"):
            cache = self.model.allocate_kv_cache(
                batch_size=1,
                max_cache_len=resolved_cache_len,
                dtype=dtype,
                device=device,
            )

        generated_ids: list[int] = []
        generated_mask: list[int] = []
        events: list[ToolCallEvent] = []
        tool_hops = 0
        stopped_reason = "max_new_tokens"
        cur_pos = 0

        def _forward_tokens(token_ids: list[int]):
            nonlocal cache, cur_pos
            inp = torch.tensor([token_ids], dtype=torch.long, device=device)
            cache_pos = torch.arange(
                cur_pos, cur_pos + len(token_ids), device=device, dtype=torch.long
            )
            use_compiled = len(token_ids) == 1 and self._decode_model is not self.model
            if use_compiled:
                try:
                    out = self._decode_model(
                        input_ids=inp,
                        past_key_values=cache,
                        use_cache=True,
                        cache_position=cache_pos,
                    )
                except Exception:
                    self._decode_model = self.model
                    out = self.model(
                        input_ids=inp,
                        past_key_values=cache,
                        use_cache=True,
                        cache_position=cache_pos,
                    )
            else:
                out = self.model(
                    input_ids=inp,
                    past_key_values=cache,
                    use_cache=True,
                    cache_position=cache_pos,
                )
            if hasattr(out, "past_key_values") and out.past_key_values is not None:
                cache = out.past_key_values
            cur_pos += len(token_ids)
            return out.logits

        try:
            with torch.no_grad():
                logits = _forward_tokens(prompt_ids)
                for _ in range(token_budget):
                    if cur_pos >= resolved_cache_len:
                        stopped_reason = "max_cache_len"
                        break
                    next_id = _select_next_token(logits, temperature=self.temperature)
                    generated_ids.append(next_id)
                    generated_mask.append(1)

                    if end_id is not None and next_id == end_id:
                        stopped_reason = "end_token"
                        break
                    if eos_id is not None and next_id == int(eos_id):
                        stopped_reason = "eos_token"
                        break

                    # Feed the newly emitted token into the static KV cache.
                    logits = _forward_tokens([next_id])

                    raw_text = self.tokenizer.decode(
                        generated_ids, skip_special_tokens=False
                    )
                    if stop_suffixes and any(raw_text.endswith(s) for s in stop_suffixes):
                        stopped_reason = "end_token"
                        break

                    triggered_tool: str | None = None
                    triggered_payload: str | None = None
                    if search_close_id is not None and next_id == search_close_id:
                        triggered_tool = "search"
                    elif python_close_id is not None and next_id == python_close_id:
                        triggered_tool = "python"
                    elif raw_text.endswith(SEARCH_CLOSE_TOKEN):
                        triggered_tool = "search"
                    elif raw_text.endswith(PYTHON_CLOSE_TOKEN):
                        triggered_tool = "python"
                    elif self.chat_format != "trainlm" and (
                        (xml_tool_close_id is not None and next_id == xml_tool_close_id)
                        or raw_text.endswith(_XML_TOOL_CALL_CLOSE)
                    ):
                        xml_body = _extract_latest_tag_payload(
                            raw_text, _XML_TOOL_CALL_OPEN, _XML_TOOL_CALL_CLOSE
                        )
                        if xml_body is not None:
                            parsed_tool, parsed_arg = _parse_xml_tool_call(xml_body)
                            if parsed_tool in {"search", "python"}:
                                triggered_tool = parsed_tool
                                triggered_payload = parsed_arg

                    if triggered_tool is not None:
                        if tool_hops >= hop_budget:
                            stopped_reason = "max_tool_hops"
                            break
                        if triggered_tool == "search":
                            query = (
                                triggered_payload
                                if triggered_payload is not None
                                else _extract_latest_tag_payload(
                                    raw_text, SEARCH_OPEN_TOKEN, SEARCH_CLOSE_TOKEN
                                )
                            )
                            tool_res: ToolExecutionResult = execute_search_tool(
                                query or "",
                                backend=active_search,
                                max_results=self.search_max_results,
                                timeout_s=self.search_timeout_s,
                            )
                        else:
                            code = (
                                triggered_payload
                                if triggered_payload is not None
                                else _extract_latest_tag_payload(
                                    raw_text, PYTHON_OPEN_TOKEN, PYTHON_CLOSE_TOKEN
                                )
                            )
                            tool_res = execute_python_sandbox(
                                code or "",
                                timeout_s=self.python_timeout_s,
                            )

                        tool_hops += 1
                        events.append(
                            ToolCallEvent(
                                hop=tool_hops,
                                tool=tool_res.tool,
                                query=tool_res.query,
                                output=tool_res.output,
                                ok=tool_res.ok,
                                timed_out=tool_res.timed_out,
                            )
                        )
                        inj_text = self._format_tool_injection(tool_res.output)
                        inj_ids = _encode_special_or_text(self.tokenizer, inj_text)
                        if cur_pos + len(inj_ids) >= resolved_cache_len:
                            stopped_reason = "max_cache_len"
                            break
                        generated_ids.extend(inj_ids)
                        generated_mask.extend([0] * len(inj_ids))
                        logits = _forward_tokens(inj_ids)
        finally:
            if was_training and hasattr(self.model, "train"):
                self.model.train()

        raw_assistant = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        answer = extract_final_answer(raw_assistant, chat_format=self.chat_format)
        return ToolLoopTrace(
            prompt=prompt,
            answer=answer,
            raw_assistant_text=raw_assistant,
            events=tuple(events),
            tool_hops=tool_hops,
            generated_tokens=len(generated_ids),
            stopped_reason=stopped_reason,
            prompt_token_ids=tuple(prompt_ids),
            response_token_ids=tuple(generated_ids),
            response_loss_mask=tuple(generated_mask),
        )


__all__ = [
    "ChatFormat",
    "ToolCallEvent",
    "ToolLoopRunner",
    "ToolLoopTrace",
    "extract_final_answer",
    "format_qna_prompt",
]
