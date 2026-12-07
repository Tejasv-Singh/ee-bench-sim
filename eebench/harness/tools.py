"""Tool schemas (OpenAI function-calling format) and the system prompt shown to every model."""

TOOLS = [
    {"type": "function", "function": {
        "name": "list_instruments",
        "description": "List the bench instruments with their modes, ranges, resolution and accuracy specifications.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "list_probe_points",
        "description": "List the probe points you can connect instruments to, with what each one is and which "
                       "instrument can connect to it.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "configure",
        "description": "Set an instrument's mode and range. Ranges are given as listed by list_instruments, "
                       "or 'auto'.",
        "parameters": {"type": "object", "properties": {
            "instrument": {"type": "string", "description": "dmm, clamp_meter or power_analyzer"},
            "mode": {"type": "string", "description": "e.g. VAC, IAC, POWER"},
            "range": {"type": "string", "description": "e.g. '600 V', '600 A', '600V/200A' or 'auto'"},
        }, "required": ["instrument", "mode", "range"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "measure",
        "description": "Take one reading with a configured instrument at a probe point (exact name from "
                       "list_probe_points).",
        "parameters": {"type": "object", "properties": {
            "instrument": {"type": "string"},
            "probe_point": {"type": "string"},
        }, "required": ["instrument", "probe_point"], "additionalProperties": False}}},
]

SYSTEM_PROMPT = """You are an electrical engineer working at a lab bench. The circuit in front of you is hidden: \
you cannot see its parameters and can learn about it only by measuring with the bench instruments through the \
tools. The instruments behave like real ones: each has finite ranges ('OL' means the input exceeds the selected \
range), finite display resolution and a datasheet accuracy. You can read their specifications with \
list_instruments and the available connection points with list_probe_points.

You have a budget of {max_tool_calls} tool calls for this task, counting invalid calls. Exceeding it ends the \
task as a failure, so plan your measurements.

When you have the answer, reply with a final message that contains only the JSON object described in the task \
(no tool call in that message)."""
