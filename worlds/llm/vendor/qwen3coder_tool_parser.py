# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Vendored from
#   https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/qwen3coder_tool_parser.py
# (which is the same file as upstream vLLM's
#   vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py).
#
# Trimmed to the non-streaming entry points (extract_tool_calls,
# _get_function_calls, _parse_xml_function_call, _convert_param_value,
# _get_arguments_config) plus the four regex patterns. Streaming, the
# vLLM ``ToolParser`` base class, the registration decorator, the
# pydantic protocol classes, and the tokenizer wiring are dropped:
# we only need to re-parse a single ``model_output`` string against a
# list of OpenAI-format ``tools`` dicts and get back a list of
# ``{"name": ..., "arguments": "<json>"}`` dicts.
#
# This module exists because installing the full ``vllm`` Python package
# upgrades torch / transformers and would regress the perception stack;
# vendoring the parser keeps the environment slim.

"""Non-streaming Qwen3-Coder tool-call parser (vendored from vLLM).

Re-parses a single model-output string against a list of OpenAI-format
``tools`` dicts and returns ``{"name", "arguments"}`` call dicts. Used by
the Reasoner and Grader LLM loops to recover tool calls the server did not
return in structured form. See the header comment for provenance and the
trimming applied to the upstream file.
"""

from __future__ import annotations

import ast
import json
import logging
import re
import uuid
from typing import Any

logger = logging.getLogger(__name__)


_TOOL_CALL_PREFIX = "<function="

_tool_call_regex = re.compile(
    r"<tool_call>(.*?)</tool_call>|<tool_call>(.*?)$", re.DOTALL
)
_tool_call_function_regex = re.compile(
    r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL
)
_tool_call_parameter_regex = re.compile(
    r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)",
    re.DOTALL,
)


def _get_arguments_config(func_name: str, tools: list[dict] | None) -> dict:
    """Extract the parameter properties dict for ``func_name`` from ``tools``.

    ``tools`` is the OpenAI chat-completions ``tools`` array shape
    (``[{"type": "function", "function": {"name": ..., "parameters": {...}}}]``).
    """
    if not tools:
        return {}
    for config in tools:
        if not isinstance(config, dict):
            continue
        if config.get("type") != "function":
            continue
        fn = config.get("function") or {}
        if fn.get("name") != func_name:
            continue
        params = fn.get("parameters") or {}
        if isinstance(params, dict) and "properties" in params:
            return params["properties"]
        if isinstance(params, dict):
            return params
        return {}
    logger.warning("Tool %r is not defined in the tools list.", func_name)
    return {}


def _convert_param_value(
    param_value: str, param_name: str, param_config: dict, func_name: str
) -> Any:
    """Convert a string parameter value based on its declared schema type."""
    if param_value.lower() == "null":
        return None

    if param_name not in param_config:
        if param_config != {}:
            logger.warning(
                "Parsed parameter %r is not defined in the tool parameters "
                "for tool %r, returning the string value.",
                param_name,
                func_name,
            )
        return param_value

    if (
        isinstance(param_config[param_name], dict)
        and "type" in param_config[param_name]
    ):
        param_type = str(param_config[param_name]["type"]).strip().lower()
    else:
        param_type = "string"
    if param_type in ["string", "str", "text", "varchar", "char", "enum"]:
        return param_value
    if (
        param_type.startswith("int")
        or param_type.startswith("uint")
        or param_type.startswith("long")
        or param_type.startswith("short")
        or param_type.startswith("unsigned")
    ):
        try:
            return int(param_value)
        except (ValueError, TypeError):
            logger.warning(
                "Parsed value %r of parameter %r is not an integer in tool "
                "%r; degenerating to string.",
                param_value,
                param_name,
                func_name,
            )
            return param_value
    if param_type.startswith("num") or param_type.startswith("float"):
        try:
            float_param_value = float(param_value)
            return (
                float_param_value
                if float_param_value - int(float_param_value) != 0
                else int(float_param_value)
            )
        except (ValueError, TypeError):
            logger.warning(
                "Parsed value %r of parameter %r is not a float in tool "
                "%r; degenerating to string.",
                param_value,
                param_name,
                func_name,
            )
            return param_value
    if param_type in ["boolean", "bool", "binary"]:
        lowered = param_value.lower()
        if lowered not in ["true", "false"]:
            logger.warning(
                "Parsed value %r of parameter %r is not a boolean in tool "
                "%r; degenerating to false.",
                param_value,
                param_name,
                func_name,
            )
        return lowered == "true"
    if (
        param_type in ["object", "array", "arr"]
        or param_type.startswith("dict")
        or param_type.startswith("list")
    ):
        try:
            return json.loads(param_value)
        except (json.JSONDecodeError, ValueError):
            logger.warning(
                "Parsed value %r of parameter %r cannot be parsed with "
                "json.loads in tool %r; trying ast.literal_eval.",
                param_value,
                param_name,
                func_name,
            )
    try:
        return ast.literal_eval(param_value)
    except (ValueError, SyntaxError):
        logger.warning(
            "Parsed value %r of parameter %r cannot be ast.literal_eval'd "
            "in tool %r; degenerating to string.",
            param_value,
            param_name,
            func_name,
        )
        return param_value


def _parse_xml_function_call(
    function_call_str: str, tools: list[dict] | None
) -> dict | None:
    """Parse one ``NAME>...<parameter=KEY>VALUE</parameter>...`` body.

    Returns ``{"name": ..., "arguments": "<json>"}`` or ``None`` if the
    function-name boundary is missing.
    """
    try:
        end_index = function_call_str.index(">")
    except ValueError:
        return None
    function_name = function_call_str[:end_index]
    param_config = _get_arguments_config(function_name, tools)
    parameters = function_call_str[end_index + 1 :]
    param_dict: dict[str, Any] = {}
    for match_text in _tool_call_parameter_regex.findall(parameters):
        try:
            idx = match_text.index(">")
        except ValueError:
            continue
        param_name = match_text[:idx]
        param_value = str(match_text[idx + 1 :])
        if param_value.startswith("\n"):
            param_value = param_value[1:]
        if param_value.endswith("\n"):
            param_value = param_value[:-1]
        param_dict[param_name] = _convert_param_value(
            param_value, param_name, param_config, function_name
        )
    return {
        "name": function_name,
        "arguments": json.dumps(param_dict, ensure_ascii=False),
    }


def _get_function_calls(model_output: str) -> list[str]:
    matched_ranges = _tool_call_regex.findall(model_output)
    raw_tool_calls = [m[0] if m[0] else m[1] for m in matched_ranges]

    if not raw_tool_calls:
        raw_tool_calls = [model_output]

    raw_function_calls: list[tuple[str, str]] = []
    for tool_call in raw_tool_calls:
        raw_function_calls.extend(_tool_call_function_regex.findall(tool_call))

    return [m[0] if m[0] else m[1] for m in raw_function_calls]


def extract_tool_calls(model_output: str, tools: list[dict] | None) -> list[dict]:
    """Extract qwen3_coder XML tool calls from ``model_output``.

    Returns a list of ``{"name": ..., "arguments": "<json>"}`` dicts.
    Empty list when no tool call is present (matches upstream's
    ``tools_called=False`` shape).
    """
    if _TOOL_CALL_PREFIX not in model_output:
        return []
    try:
        function_calls = _get_function_calls(model_output)
        if not function_calls:
            return []
        out: list[dict] = []
        for fc in function_calls:
            parsed = _parse_xml_function_call(fc, tools)
            if parsed is not None:
                out.append(parsed)
        return out
    except Exception:  # noqa: BLE001 — match upstream's coarse safety net
        logger.exception("qwen3_coder tool-call extraction failed")
        return []


def mint_tool_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"
