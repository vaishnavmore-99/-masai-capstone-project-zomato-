"""Local language model for the support assistant, with the fallback the brief allows.

get_llm() tries to load Qwen2.5-0.5B-Instruct with Hugging Face transformers on CPU (free, no
account, works offline after a one-time download). If that is not possible (library missing,
download blocked, too little memory) it returns a deterministic stub with the same generate()
signature, and llm.name says which one is in use.  Set PARTD_FORCE_STUB=1 to force the stub.
"""
import json
import os

LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TRIAGE_LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

STUB_HANDLERS = []        # (marker text, function(prompt) -> str); later steps register more handlers


class StubLLM:
    """Deterministic stand-in: no model, same generate() signature, behaviour chosen by prompt type."""
    name = "deterministic stub (keyword rules; no language model was loaded)"
    is_stub = True

    def generate(self, prompt, max_new_tokens=64):
        for marker, handler in STUB_HANDLERS:
            if marker in prompt:
                return handler(prompt)
        return "I do not know."


class TransformersLLM:
    """Small open-source instruction-tuned model run through transformers on CPU."""
    is_stub = False

    def __init__(self, model_name=LLM_NAME):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = model_name
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()
        cfg = self.model.generation_config              # greedy decoding: drop the sampling settings
        cfg.temperature, cfg.top_p, cfg.top_k = None, None, None

    def generate(self, prompt, max_new_tokens=64):
        messages = [{"role": "user", "content": prompt}]
        # return_dict=True: in transformers 5.x apply_chat_template returns a BatchEncoding by default.
        inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                    return_tensors="pt", return_dict=True)
        with self._torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


_LLM = None


def get_llm():
    """Return the one shared model object (real model if it loads, otherwise the stub)."""
    global _LLM
    if _LLM is None:
        if os.environ.get("PARTD_FORCE_STUB") == "1":
            _LLM = StubLLM()
        else:
            try:
                _LLM = TransformersLLM()
            except Exception as exc:                      # library missing, blocked download, no memory
                print(f"[models] language model unavailable ({type(exc).__name__}: {exc}); "
                      "using the deterministic stub")
                _LLM = StubLLM()
    return _LLM


# ---- stub behaviour for ticket triage: keyword rules, first matching rule wins
_TRIAGE_RULES = [
    ("payment_failure", ["deducted", "debited", "charged", "payment failed", "declined", "balance"]),
    ("refund", ["refund", "money back", "reimburse"]),
    ("wrong_item", ["wrong", "missing", "different", "someone else"]),
    ("food_quality", ["cold", "stale", "hair", "soggy", "oily", "tasted bad", "smelled", "poor quality",
                      "undercooked"]),
    ("account", ["log in", "login", "account", "otp", "phone number", "address"]),
    ("delivery_delay", ["late", "rider", "hour", "waiting", "delivery time", "increasing"]),
]


def _stub_triage(prompt):
    ticket = prompt.rsplit("Ticket:", 1)[1].split("\nAnswer:")[0].strip().lower()
    for label, words in _TRIAGE_RULES:
        if any(w in ticket for w in words):
            return json.dumps({"category": label})
    return json.dumps({"category": "unknown"})


STUB_HANDLERS.append(("Allowed categories", _stub_triage))

# ---- stub behaviour for grounded RAG answers: return the top context document's text verbatim
def _stub_rag(prompt):
    block = prompt.split("Context:\n", 1)[1].split("\n\nQuestion:")[0].strip()
    first_doc = block.split("\n")[0] if block else ""
    text = first_doc.split(": ", 1)[1] if ": " in first_doc else first_doc
    return text if text else "I do not know."


STUB_HANDLERS.append(("Answer using the context below", _stub_rag))