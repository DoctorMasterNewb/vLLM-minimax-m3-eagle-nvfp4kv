# SPDX-License-Identifier: Apache-2.0
"""Pure-python MiniMax-M3 tool-call parser (vLLM --tool-parser-plugin).

dev537's built-in `minimax_m3` tool parser requires the vllm._rust_tool_parser
PyO3 extension, absent from the aarch64/GB10 nightly image. The `minimax_m2`
python parser recognizes M3's <invoke> blocks but not its XML argument
encoding (returns args={}). This plugin parses the real M3 format:

    ]<]minimax[>[<tool_call>
    ]<]minimax[>[<invoke name="get_weather">
    ]<]minimax[>[<city>Denver
    ]<]minimax[>[</city>
    ]<]minimax[>[</invoke>
    ]<]minimax[>[</tool_call>

(ns_token before every tag; scalar values ride between tags; lists use <item>;
nested maps nest tags. See the checkpoint's chat_template.jinja.)

Register with:
  --tool-parser-plugin /cache/huggingface/m3port/m3_tool_parser_plugin.py
  --tool-call-parser minimax_m3_xml
"""
import json
import re
import uuid

from vllm.tool_parsers.abstract_tool_parser import ToolParser, ToolParserManager

try:  # protocol classes moved around across vLLM versions — import defensively
    from vllm.entrypoints.openai.engine.protocol import (
        DeltaMessage, ExtractedToolCallInformation, FunctionCall, ToolCall)
except ImportError:
    from vllm.entrypoints.openai.protocol import (  # older layout
        DeltaMessage, ExtractedToolCallInformation, FunctionCall, ToolCall)

NS = "]<]minimax[>["
TC_BEGIN = NS + "<tool_call>"
TC_END = NS + "</tool_call>"
_INVOKE_RE = re.compile(r'<invoke name="([^"]+)">(.*?)</invoke>', re.DOTALL)
_TAG_RE = re.compile(r"<([A-Za-z_][\w.-]*)>(.*?)</\1>", re.DOTALL)


def _parse_body(text, schema=None):
    """XML-ish body -> python value. schema = JSON-schema node for coercion."""
    tags = _TAG_RE.findall(text)
    if not tags:
        val = text.strip()
        t = (schema or {}).get("type")
        if t in ("integer", "number", "boolean", "array", "object"):
            try:
                return json.loads(val)
            except (ValueError, TypeError):
                return val
        if t == "string":
            return val
        # no schema: leave scalars as strings (safest round-trip)
        return val
    if all(k == "item" for k, _ in tags):
        items = (schema or {}).get("items")
        return [_parse_body(v, items) for _, v in tags]
    props = (schema or {}).get("properties", {})
    return {k: _parse_body(v, props.get(k)) for k, v in tags}


def _tool_schemas(request):
    out = {}
    for t in getattr(request, "tools", None) or []:
        fn = t.function if hasattr(t, "function") else t.get("function", {})
        name = fn.name if hasattr(fn, "name") else fn.get("name")
        params = fn.parameters if hasattr(fn, "parameters") else fn.get("parameters")
        if name:
            out[name] = params or {}
    return out


def _extract(text, request):
    """-> (content_without_tool_calls, [ToolCall])"""
    calls, content = [], text
    start = text.find(TC_BEGIN)
    if start == -1:
        return text, calls
    schemas = _tool_schemas(request)
    block = text[start:]
    content = text[:start].rstrip()
    for name, body in _INVOKE_RE.findall(block.replace(NS, "\n")):
        args = _parse_body(body, schemas.get(name))
        if not isinstance(args, dict):
            args = {}
        calls.append(ToolCall(
            id=f"call_{uuid.uuid4().hex[:24]}",
            type="function",
            function=FunctionCall(name=name, arguments=json.dumps(args, ensure_ascii=False)),
        ))
    return content or None, calls


@ToolParserManager.register_module("minimax_m3_xml")
class MiniMaxM3XmlToolParser(ToolParser):

    def __init__(self, tokenizer, tools=None, **kwargs):
        super().__init__(tokenizer, tools, **kwargs)
        self._emitted = False

    def extract_tool_calls(self, model_output, request):
        content, calls = _extract(model_output, request)
        return ExtractedToolCallInformation(
            tools_called=bool(calls), tool_calls=calls, content=content)

    def extract_tool_calls_streaming(self, previous_text, current_text, delta_text,
                                     previous_token_ids, current_token_ids,
                                     delta_token_ids, request):
        # ponytail: buffer-until-complete streaming — emit all calls in one delta
        # when </tool_call> arrives; upgrade to incremental deltas if a client needs them.
        if TC_BEGIN not in current_text:
            # hold back a potential partial begin-marker at the tail
            tail = 0
            for n in range(1, min(len(TC_BEGIN), len(current_text)) + 1):
                if TC_BEGIN.startswith(current_text[-n:]):
                    tail = n
            safe = current_text[:len(current_text) - tail]
            emit = safe[len(previous_text):] if len(safe) > len(previous_text) else ""
            return DeltaMessage(content=emit) if emit else None
        if self._emitted:
            return None
        if TC_END not in current_text and not current_text.rstrip().endswith("</invoke>"):
            return None  # still inside the tool block
        content, calls = _extract(current_text, request)
        if not calls:
            return None
        self._emitted = True
        try:
            from vllm.entrypoints.openai.engine.protocol import (DeltaFunctionCall,
                                                                 DeltaToolCall)
        except ImportError:
            from vllm.entrypoints.openai.protocol import DeltaFunctionCall, DeltaToolCall
        return DeltaMessage(tool_calls=[
            DeltaToolCall(index=i, id=c.id, type="function",
                          function=DeltaFunctionCall(name=c.function.name,
                                                     arguments=c.function.arguments))
            for i, c in enumerate(calls)
        ])


if __name__ == "__main__":  # self-check: parses the template's documented format
    sample = (f"Sure.{TC_BEGIN}{NS}<invoke name=\"get_weather\">"
              f"{NS}<city>Denver{NS}</city>{NS}<days>3{NS}</days>"
              f"{NS}</invoke>{TC_END}")

    class _Req:
        tools = [{"function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"},
                                             "days": {"type": "integer"}}}}}]

    content, calls = _extract(sample, _Req())
    assert content == "Sure.", content
    assert calls[0].function.name == "get_weather"
    assert json.loads(calls[0].function.arguments) == {"city": "Denver", "days": 3}
    print("self-check OK:", calls[0].function.arguments)


# ---------------------------------------------------------------------------
# Reasoning parser: strip <mm:think>...</mm:think> into reasoning_content.
# Text-based and O(1)-per-delta — the built-in minimax_m3 parser both leaked
# the tags into content on this checkpoint AND cost ~30% streaming throughput
# (token-id marker matching per delta). Registered here so one plugin file
# serves both parsers: --reasoning-parser m3_mmthink.
# ---------------------------------------------------------------------------
from vllm.reasoning.abs_reasoning_parsers import (ReasoningParser,
                                                  ReasoningParserManager)

_THINK_START = "<mm:think>"
_THINK_END = "</mm:think>"


@ReasoningParserManager.register_module("m3_mmthink")
class MmThinkReasoningParser(ReasoningParser):

    def __init__(self, tokenizer, *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)
        self._end_ids = None
        self._emitted_upto = 0
        # if generation starts mid-think (template prefilled <mm:think>),
        # text before </mm:think> with no start marker is reasoning
        self._assume_reasoning = False

    # --- non-streaming ----------------------------------------------------
    def extract_reasoning(self, model_output, request):
        s = model_output
        if _THINK_START in s:
            pre, _, rest = s.partition(_THINK_START)
            reasoning, sep, post = rest.partition(_THINK_END)
            if sep:
                return reasoning, (pre + post).lstrip("\n") or None
            return rest, None  # unterminated think: all reasoning
        # template may prefill the start marker (thinking_mode=enabled)
        if _THINK_END in s:
            reasoning, _, post = s.partition(_THINK_END)
            return reasoning, post.lstrip("\n") or None
        return None, s

    # --- streaming ----------------------------------------------------------
    def extract_reasoning_streaming(self, previous_text, current_text,
                                    delta_text, previous_token_ids,
                                    current_token_ids, delta_token_ids):
        from vllm.entrypoints.openai.engine.protocol import DeltaMessage

        # Absolute char ranges in current_text:
        #   [0, rs)                    -> content (text before think block)
        #   [rs, re_)                  -> marker/reasoning bookkeeping
        #   [re_, ...)                 -> content after the block
        sp = current_text.find(_THINK_START)
        ep = current_text.find(_THINK_END)

        # hold back any suffix that could be a partial marker
        hold = 0
        for n in range(1, min(len(_THINK_END), len(current_text)) + 1):
            tail = current_text[-n:]
            if _THINK_END.startswith(tail) or _THINK_START.startswith(tail):
                hold = n
        bound = len(current_text) - hold

        def classify(a, b):
            """text[a:b] -> (reasoning_str, content_str), markers dropped."""
            r, c = [], []
            for i in range(a, b):
                if sp != -1 and sp <= i < sp + len(_THINK_START):
                    continue
                if ep != -1 and ep <= i < ep + len(_THINK_END):
                    continue
                in_reason = (
                    (sp != -1 and i >= sp + len(_THINK_START) and (ep == -1 or i < ep))
                    or (sp == -1 and ep != -1 and i < ep)   # prefilled start marker
                    or (sp == -1 and ep == -1 and self._assume_reasoning)
                )
                (r if in_reason else c).append(current_text[i])
            return "".join(r), "".join(c)

        prev_bound = getattr(self, "_emitted_upto", 0)
        if bound <= prev_bound:
            return None
        reasoning, content = classify(prev_bound, bound)
        self._emitted_upto = bound
        if ep != -1 and content:
            content = content.lstrip("\n") if prev_bound <= ep else content
        out = {}
        if reasoning:
            out["reasoning"] = reasoning
        if content:
            out["content"] = content
        return DeltaMessage(**out) if out else None

    # --- structured-output/engine hooks ------------------------------------
    def is_reasoning_end(self, input_ids):
        if self._end_ids is None:
            try:
                self._end_ids = tuple(
                    self.model_tokenizer.encode(_THINK_END,
                                                add_special_tokens=False))
            except Exception:
                self._end_ids = ()
        n = len(self._end_ids)
        if not n:
            return True
        ids = tuple(input_ids[-(n + 8):])
        for i in range(len(ids) - n + 1):
            if ids[i:i + n] == self._end_ids:
                return True
        return False

    def extract_content_ids(self, input_ids):
        return input_ids
