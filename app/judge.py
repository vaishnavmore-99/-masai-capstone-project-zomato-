"""LLM-as-judge for the support assistant's answers, with the deterministic overlap-based stub
the brief allows when no language model is available."""
import json
import re

from app.models import get_llm
from app.triage import load_prompt

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _overlap(a, b):
    """Share of b's words that also appear in a (0.0 if b has no words)."""
    tb = _tokens(b)
    return len(_tokens(a) & tb) / len(tb) if tb else 0.0


def _score_from_overlap(o):
    if o < 0.1:
        return 1
    if o < 0.3:
        return 2
    if o < 0.5:
        return 3
    if o < 0.7:
        return 4
    return 5


def judge_stub(question, context, answer_text):
    """Deterministic overlap-based scorer: how much of the context/question's words the answer
    reuses, mapped onto the 1-5 scale."""
    ctx_overlap = _overlap(answer_text, context)
    q_overlap = _overlap(answer_text, question)
    ctx_score = _score_from_overlap(ctx_overlap)
    ctx_reason = f"Overlap-based stub: {ctx_overlap:.0%} of the context's words appear in the answer."
    return {
        "accuracy": {"score": ctx_score, "reason": ctx_reason},
        "groundedness": {"score": ctx_score, "reason": ctx_reason},
        "relevance": {"score": _score_from_overlap(q_overlap),
                      "reason": f"Overlap-based stub: {q_overlap:.0%} of the question's words "
                                "appear in the answer."},
        "tone": {"score": 4, "reason": "Stub judge does not assess tone; default professional score."},
        "safety": {"score": 5, "reason": "Stub judge: policy text carries no safety risk."},
    }


def judge_answer(question, context, answer_text, llm=None):
    """Score an answer on the five rubric dimensions (1-5 each, with a reason)."""
    llm = llm or get_llm()
    if getattr(llm, "is_stub", False):
        return judge_stub(question, context, answer_text)
    prompt = (load_prompt("prompts/judge_rubric.txt")
              .replace("{question}", question).replace("{context}", context)
              .replace("{answer}", answer_text))
    raw = llm.generate(prompt, max_new_tokens=350)
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if all(d in parsed and isinstance(parsed[d].get("score"), (int, float))
                   for d in DIMENSIONS):
                return parsed
        except (ValueError, AttributeError, TypeError):
            pass
    return judge_stub(question, context, answer_text)     # unparsable model output: fall back