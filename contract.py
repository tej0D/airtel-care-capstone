"""Single-source extraction contract, prompt builder, strict JSON parser, and validator."""
import json

CONTRACT = {
    "reasoning": {"type": "str", "nullable": False, "description": "string (one sentence)"},
    "customer_name": {"type": "str", "nullable": True, "description": "string or null"},
    "product": {"type": "str", "nullable": True, "description": "string or null"},
    "issue_type": {
        "type": "str",
        "nullable": False,
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "str",
        "nullable": False,
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "bool", "nullable": False, "description": "boolean"},
    "amount_inr": {"type": "number", "nullable": True, "description": "number or null"},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    parts = [
        "Write only valid JSON following this contract:",
        json.dumps(CONTRACT),
    ]
    if feedback:
        parts.append(feedback)
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def parse(raw):
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def check(result):
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key '{key}'")
            continue
        val = result[key]
        if val is None:
            if not spec["nullable"]:
                problems.append(f"'{key}' must not be null")
            continue
        expected_type = spec["type"]
        if expected_type == "str":
            if not isinstance(val, str):
                problems.append(f"'{key}' must be a string")
                continue
        elif expected_type == "bool":
            if not isinstance(val, bool):
                problems.append(f"'{key}' must be a boolean")
                continue
        elif expected_type == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                problems.append(f"'{key}' must be a number")
                continue
        if "allowed" in spec and val not in spec["allowed"]:
            problems.append(f"'{key}'={val!r} not in {spec['allowed']}")
    return problems
