#!/usr/bin/env python3
"""
Function parser for extracting function names, parameter names, and values from string function calls.

Uses Python's ``tokenize`` and ``ast`` modules so that nested parentheses,
strings containing ')' characters, tuples, dicts, etc. are handled correctly.
"""

import ast
import io
import json
import keyword
import logging
import re
import tokenize
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

from jsonschema import SchemaError, ValidationError
from jsonschema.validators import validator_for
from openai.types.responses import ResponseFunctionToolCall
from pydantic import BaseModel
from referencing import Registry
from referencing.exceptions import Unresolvable

from speech_to_speech.LLM.tool_call.function_tool import FunctionTool
from speech_to_speech.LLM.tool_call.signature_from_schema import (
    parameter_names_from_schema,
    signature_from_schema,
)
from speech_to_speech.pipeline.transcript_logging import transcript_for_log
from speech_to_speech.utils.utils import _generate_id

logger = logging.getLogger(__name__)

_POSITIONAL_RE = re.compile(r"^__arg_\d+__$")
# JSON spellings of Python's constants. Models used to JSON tool calls often
# write them inside a Python-style call.
_JSON_CONSTANTS = {"true": True, "false": False, "null": None}
_LENIENT_CALL_RE = re.compile(
    r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*"
    r"\((?:[^()\"']+|\"(?:\\.|[^\"])*\"|'(?:\\.|[^'])*')*\)"
)


# ── AST / tokenize helpers ───────────────────────────────────────────


def _split_top_level_calls(source: str) -> List[str]:
    """Split *source* into individual ``name(...)`` expression strings.

    Uses the tokenizer to walk tokens and track parenthesis depth so that
    nested parens, strings with ')' chars, etc. are handled correctly.
    """
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    # Offset of each line in *source*, to slice calls out by token position.
    line_offsets = [0]
    for line in io.StringIO(source).readlines():
        line_offsets.append(line_offsets[-1] + len(line))
    calls: List[str] = []
    i = 0

    while i < len(tokens):
        tok = tokens[i]
        if tok.type != tokenize.NAME:
            i += 1
            continue

        start = i
        j = i + 1

        # Walk past dotted attribute access (e.g. ``mobile.click``)
        while j + 1 < len(tokens) and tokens[j].string == "." and tokens[j + 1].type == tokenize.NAME:
            j += 2

        if j >= len(tokens) or tokens[j].string != "(":
            i += 1
            continue

        # Track balanced parens
        depth = 0
        end = None
        k = j
        while k < len(tokens):
            t = tokens[k]
            if t.type == tokenize.OP and t.string == "(":
                depth += 1
            elif t.type == tokenize.OP and t.string == ")":
                depth -= 1
                if depth == 0:
                    end = k
                    break
            k += 1

        if end is None:
            i += 1
            continue

        (start_row, start_col), (end_row, end_col) = tokens[start].start, tokens[end].end
        calls.append(source[line_offsets[start_row - 1] + start_col : line_offsets[end_row - 1] + end_col])
        i = end + 1

    return calls


def _split_simple_calls_with_regex(source: str) -> List[str]:
    """Extract complete simple ``name(args)`` spans from malformed model output.

    This fallback can recover well-formed siblings before a tokenizer error,
    but not the incomplete call that caused the tokenizer error.
    """
    return [match.group(0).strip() for match in _LENIENT_CALL_RE.finditer(source)]


def _parse_function_exprs(
    expressions: List[str],
    pattern_to_match: list[str],
    *,
    skip_invalid: bool = False,
) -> List["FunctionToolCall"]:
    results: List[FunctionToolCall] = []
    for expr in expressions:
        try:
            call = _parse_call_expr(expr)
        except Exception:
            if skip_invalid:
                continue
            raise
        if pattern_to_match and all(pattern not in call.function_name for pattern in pattern_to_match):
            continue
        results.append(call)
    return results


def _extract_function_name(node: ast.expr) -> str:
    """Return the dotted function name from a Call node's ``func`` attribute."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _extract_function_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    raise ValueError(f"Unsupported function target: {ast.dump(node)}")


def _literal_from_ast(node: ast.AST) -> Any:
    """Convert an AST node to a Python literal value."""
    if isinstance(node, ast.Constant):
        return node.value

    if isinstance(node, ast.Name):
        return _JSON_CONSTANTS.get(node.id, node.id)

    if isinstance(node, ast.List):
        return [_literal_from_ast(elt) for elt in node.elts]

    if isinstance(node, ast.Tuple):
        return [_literal_from_ast(elt) for elt in node.elts]

    if isinstance(node, ast.Dict):
        return {
            _literal_from_ast(key): _literal_from_ast(value)
            for key, value in zip(node.keys, node.values)
            if key is not None
        }

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _literal_from_ast(node.operand)
        if not isinstance(value, (int, float)):
            raise ValueError(f"Unsupported unary literal: {ast.dump(node)}")
        return -value if isinstance(node.op, ast.USub) else value

    raise ValueError(f"Unsupported literal: {ast.dump(node)}")


def _parse_call_expr(expr: str) -> "FunctionToolCall":
    """Parse a single ``name(args...)`` expression string into a FunctionToolCall."""
    parsed = ast.parse(expr, mode="eval").body
    if not isinstance(parsed, ast.Call):
        raise ValueError(f"Expression is not a function call: {expr!r}")

    parameters: "OrderedDict[str, Any]" = OrderedDict()

    for idx, arg in enumerate(parsed.args):
        parameters[f"__arg_{idx}__"] = _literal_from_ast(arg)

    for kw in parsed.keywords:
        if kw.arg is None:
            raise ValueError("**kwargs are not supported")
        parameters[kw.arg] = _literal_from_ast(kw.value)

    return FunctionToolCall(
        function_name=_extract_function_name(parsed.func),
        parameters=parameters,
        original_string=expr,
    )


# ── Data model ───────────────────────────────────────────────────────


class FunctionToolCall(BaseModel):
    """Represents a parsed function call with its parameters."""

    function_name: str
    parameters: Dict[str, Any]
    original_string: str
    description: str = ""
    # Native calls use raw schema names, without Python aliases or positional markers.
    json_call: bool = False

    def to_realtime_function_tool_call(
        self,
        function_tools: list[FunctionTool] | None = None,
    ) -> ResponseFunctionToolCall:
        positional_keys = [] if self.json_call else [k for k in self.parameters if _POSITIONAL_RE.match(k)]
        arguments = {k: v for k, v in self.parameters.items() if k not in positional_keys}

        if function_tools is None:
            # Without the tool schema there is no parameter order to bind against.
            if positional_keys:
                logger.warning(
                    "Dropping positional arguments for '%s': %s",
                    self.function_name,
                    set(positional_keys),
                )
        else:
            tool = next(
                (t for t in function_tools if t.name == self.function_name),
                None,
            )
            if tool is None:
                available = [t.name for t in function_tools]
                raise ValueError(f"Function '{self.function_name}' not found in available tools: {available}")

            schema = tool.parameters if isinstance(tool.parameters, dict) else {}
            properties = schema.get("properties", {})
            required = set(schema.get("required", []))

            # The tool prompt shows a Python signature built by signature_from_schema,
            # so a positional call binds against that same parameter order.
            if positional_keys:
                parameter_names = list(signature_from_schema(schema).parameters)
                if len(positional_keys) > len(parameter_names):
                    raise ValueError(
                        f"Too many positional arguments for '{self.function_name}': "
                        f"got {len(positional_keys)}, expected at most {len(parameter_names)}"
                    )
                bound = {}
                for key, name in zip(positional_keys, parameter_names):
                    if name in arguments:
                        raise ValueError(
                            f"Parameter '{name}' of '{self.function_name}' got both a positional and a named value"
                        )
                    bound[name] = self.parameters[key]
                arguments = {**bound, **arguments}

            # The prompt shows aliases for property names that are not Python
            # identifiers; map a Python-style call's names back to the schema keys.
            # JSON tool calls already use the schema keys.
            if not self.json_call:
                original_names = {alias: name for name, alias in parameter_names_from_schema(schema).items()}
                arguments = {original_names.get(key, key): value for key, value in arguments.items()}

            undeclared = {k for k in arguments if k not in properties}
            if undeclared:
                logger.warning(
                    "Dropping undeclared parameters for '%s': %s",
                    self.function_name,
                    undeclared,
                )
                arguments = {k: v for k, v in arguments.items() if k in properties}

            missing = required - set(arguments.keys())
            if missing:
                raise ValueError(f"Missing required parameters for '{self.function_name}': {missing}")

        return ResponseFunctionToolCall(
            name=self.function_name,
            arguments=json.dumps(arguments),
            call_id=_generate_id("call"),
            type="function_call",
            id=_generate_id("fc"),
            status="in_progress",
        )


# ── Public API ───────────────────────────────────────────────────────

# Many open models (Qwen, Hermes-style fine-tunes, ...) have a native tool-call
# syntax, ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``. They
# tend to fall back to it once earlier tool calls appear in the chat history,
# because chat templates render past calls that way. Recognising it keeps those
# calls from being spoken aloud as text.
JSON_TOOL_CALL_ENTER = "<tool_call>"
JSON_TOOL_CALL_END = "</tool_call>"


def find_json_tool_call_end(block: str) -> int | None:
    """Return the closing tag's end offset, ignoring tags inside JSON strings."""
    in_string = False
    escaped = False
    for index, char in enumerate(block):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif block.startswith(JSON_TOOL_CALL_END, index):
            return index + len(JSON_TOOL_CALL_END)
    return None


def format_history_call(name: str, arguments: dict[str, Any], aliases: dict[str, str] | None) -> str | None:
    """Render a previous call only when the Python syntax preserves its names."""
    if aliases is None or not name.isascii() or not name.isidentifier() or keyword.iskeyword(name):
        return None
    fields = []
    for key, value in arguments.items():
        alias = aliases.get(key)
        # Python normalizes Unicode identifiers and the parser reserves its positional markers.
        if alias is None or not alias.isascii() or _POSITIONAL_RE.fullmatch(alias):
            return None
        fields.append(f"{alias}={value!r}")
    # Escape delimiters inside string literals, including nested lists and dicts.
    args = ", ".join(fields).replace("<", "\\x3c")
    return f"<code>{name}({args})</code>"


def find_tool_call_end(block: str) -> int | None:
    """Find a native block's end without treating parameter text as markup."""
    inner = block.removeprefix(JSON_TOOL_CALL_ENTER).lstrip()
    if not inner.startswith("<function="):
        return find_json_tool_call_end(block)
    # Qwen parameters are raw text, not XML-escaped or JSON-quoted strings.
    index = 0
    while index < len(block):
        if block.startswith("<parameter=", index):
            end = block.find("</parameter>", index)
            if end < 0:
                return None
            index = end + len("</parameter>")
        elif block.startswith(JSON_TOOL_CALL_END, index):
            return index + len(JSON_TOOL_CALL_END)
        else:
            index += 1
    return None


def parse_tool_call_block(block: str, function_tools: list[FunctionTool]) -> List[FunctionToolCall]:
    """Decode native JSON or Qwen function/parameter tags into a common call."""
    inner = block.removeprefix(JSON_TOOL_CALL_ENTER).removesuffix(JSON_TOOL_CALL_END).strip()
    if not inner.startswith("<function="):
        return parse_json_tool_call_block(block)
    try:
        match = re.fullmatch(r"<function=([^<>\s]+)>\s*(.*?)\s*</function>", inner, re.DOTALL)
        if match is None:
            raise ValueError("incomplete function block")
        name, body = match.groups()
        tool = next((tool for tool in function_tools if tool.name == name), None)
        if tool is None:
            raise ValueError(f"undeclared function {name!r}")
        schema = tool.parameters if isinstance(tool.parameters, dict) else {}
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ValueError("invalid parameter schema")
        validator_type = validator_for(schema)
        validator_type.check_schema(schema)
        # Client schemas may resolve local definitions but must never fetch URLs.
        validator = validator_type(schema, registry=Registry())
        arguments: dict[str, Any] = {}
        while body.strip():
            parameter = re.match(r"\s*<parameter=([^<>]+)>(.*?)</parameter>", body, re.DOTALL)
            if parameter is None:
                raise ValueError("invalid parameter block")
            key, value = parameter.groups()
            if key in arguments or key not in properties:
                raise ValueError(f"duplicate or undeclared parameter {key!r}")
            # The native template puts one newline around each value. Preserve
            # the value itself, including quotes and significant whitespace.
            value = value.removeprefix("\n").removesuffix("\n")
            # Prefer raw text when the schema accepts it: native string values
            # have no quotes or escaping to distinguish them from JSON literals.
            if next(validator.descend(value, properties[key]), None) is None:
                arguments[key] = value
            else:
                # Jinja stringifies scalar booleans/null as Python literals;
                # containers use JSON. Accept both without evaluating code.
                scalar = {"True": "true", "False": "false", "None": "null"}.get(value.strip(), value)
                arguments[key] = json.loads(scalar)
            body = body[parameter.end() :]
        # json.loads also accepts infinities, including inside arrays and objects.
        json.dumps(arguments, allow_nan=False)
        validator.validate(arguments)
        return [FunctionToolCall(function_name=name, parameters=arguments, original_string=block, json_call=True)]
    except (ValueError, TypeError, ValidationError, SchemaError, Unresolvable) as exc:
        logger.warning("Ignoring invalid Qwen tool call (%s)", type(exc).__name__)
        return []


def parse_json_tool_call_block(block: str) -> List[FunctionToolCall]:
    """Parse one ``<tool_call>{json}</tool_call>`` block into function calls.

    Accepts a single object or a list of objects, each with ``name`` and
    ``arguments`` (or ``parameters``); ``arguments`` may itself be a JSON string.
    Returns an empty list when the block isn't valid JSON of that shape.
    """
    inner = block.strip()
    if inner.startswith(JSON_TOOL_CALL_ENTER):
        inner = inner[len(JSON_TOOL_CALL_ENTER) :]
    if inner.endswith(JSON_TOOL_CALL_END):
        inner = inner[: -len(JSON_TOOL_CALL_END)]
    try:
        payload = json.loads(inner.strip())
    except json.JSONDecodeError:
        logger.warning("Ignoring malformed <tool_call> block: %s", transcript_for_log(block[:200]))
        return []
    items = payload if isinstance(payload, list) else [payload]
    calls: List[FunctionToolCall] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        args = item.get("arguments", item.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if not isinstance(args, dict):
            continue
        calls.append(
            FunctionToolCall(function_name=item["name"], parameters=args, original_string=block, json_call=True)
        )
    return calls


def parse_function_call(function_string: str, pattern_to_match: list[str] = []) -> List[FunctionToolCall]:
    """Parse a function call string and extract all function calls found.

    Args:
        function_string: String representation of function calls.
        pattern_to_match: If non-empty, only calls whose function name
            contains at least one of these substrings are returned.

    Returns:
        List of FunctionToolCall objects with parsed information.
    """
    function_string = function_string.strip()
    if not function_string:
        return []

    try:
        expressions = _split_top_level_calls(function_string)
    except tokenize.TokenError:
        return _parse_function_exprs(
            _split_simple_calls_with_regex(function_string),
            pattern_to_match,
            skip_invalid=True,
        )

    return _parse_function_exprs(expressions, pattern_to_match)


def extract_function_calls_from_text(text: str, block_regex: str = ".*") -> Tuple[str, List[FunctionToolCall]]:
    """Extract function calls from delimited code blocks inside *text*.

    The LLM is prompted to wrap tool calls inside code-block delimiters
    (e.g. ``<code>func(x=1)</code>``).  This function finds those blocks,
    parses the function calls within them, and returns the remaining text
    (with blocks stripped) alongside the parsed calls.

    Args:
        text: Full model output potentially containing code blocks.
        block_regex: Regex matching the code-block delimiters **and** their
            content (e.g. ``r"<code>.*?</code>"``).  Only text **inside**
            matched blocks is scanned for function calls.

    Returns:
        ``(outside_text, function_calls)`` -- the text with blocks stripped
        and the parsed function calls found inside the blocks.
    """
    if not block_regex:
        return text, []

    matches = list(re.finditer(block_regex, text, flags=re.DOTALL))
    if not matches:
        return text, []

    outside = re.sub(block_regex, "", text, flags=re.DOTALL)
    inside = " ".join(match.group(0) for match in matches).strip()
    if not inside:
        return outside, []

    try:
        return outside, parse_function_call(inside)
    except Exception:
        return outside, []
