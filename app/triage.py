"""Ticket triage: classify_ticket() runs a prompt through the local model and validates the answer."""
import json
import re

from app.models import TRIAGE_LABELS, get_llm


def load_prompt(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def parse_category(raw):
    """Return the label if raw contains JSON like {"category": "<one of the six>"}, otherwise None."""
    match = re.search(r"\{[^{}]*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        label = json.loads(match.group(0)).get("category")
    except (ValueError, AttributeError):
        return None
    label = str(label).strip().lower() if label is not None else None
    return label if label in TRIAGE_LABELS else None


def classify_ticket(text, prompt, llm=None):
    """Greedy (deterministic) decoding, JSON parsing and label validation.
    Returns (label or None, raw model output); None means an unparsable or invalid output."""
    llm = llm or get_llm()
    raw = llm.generate(prompt.replace("{ticket}", text), max_new_tokens=24)
    return parse_category(raw), raw