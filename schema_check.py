"""Schema validation for subscriber records."""
import math

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def safe_int(val):
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def safe_float(val):
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (ValueError, TypeError):
        return None


def validate_record(record, schema=SCHEMA):
    """Validate a single record dict against schema without normalising values."""
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field)
        s_val = "" if raw_val is None else str(raw_val).strip()

        if rules.get("required") and s_val in MISSING_TOKENS:
            violations.append((field, "required"))
            continue

        if s_val in MISSING_TOKENS:
            continue

        ftype = rules.get("type", "str")
        if ftype == "int":
            val = safe_int(s_val)
            if val is None:
                violations.append((field, "type"))
                continue
        elif ftype == "float":
            val = safe_float(s_val)
            if val is None:
                violations.append((field, "type"))
                continue
        else:
            val = str(raw_val)

        if "min" in rules and val < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and val > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and val not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations
