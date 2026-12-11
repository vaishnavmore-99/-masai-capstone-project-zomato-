"""Part D: support assistant (triage, retrieval, guardrails, evaluation).
Run from the repo root:   python scripts/partD_support_assistant.py
Built step by step.  Step 1 = task 1 (ticket triage).   Every random seed is 42.
The report is written when the script ends, so new blocks are simply added at the END.
"""
import atexit
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # always run from the repo root

from app.models import TRIAGE_LABELS, get_llm      # noqa: E402
from app.triage import classify_ticket, load_prompt  # noqa: E402

SEED = 42
REPORT_PATH = "reports/partD_support_assistant.md"
report = []


def write_report():
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(report))
    print(f"written: {REPORT_PATH}")


atexit.register(write_report)


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


llm = get_llm()
print(f"Language model in use: {llm.name}")
report += ["# Part D: support assistant\n",
           f"**Language model used for this run:** {llm.name}.\n"]

# ============================================================ TASK 1: prompt-engineered triage
tickets = pd.read_csv("data/tickets.csv")
eval_tickets = tickets.sample(100, random_state=SEED)                     # the 100 evaluation tickets
eval_texts = set(eval_tickets["text"])
print(f"Evaluation sample: {len(eval_tickets)} tickets, {len(eval_texts)} distinct texts")

zero_prompt = load_prompt("prompts/triage_zero_shot.txt")
few_prompt = load_prompt("prompts/triage_few_shot.txt")
for name, prompt in [("zero-shot", zero_prompt), ("few-shot", few_prompt)]:
    assert "{ticket}" in prompt and all(label in prompt for label in TRIAGE_LABELS), name
    # required elements: role, task, constraint (exactly one label) and the JSON output format
    assert "You are a" in prompt and "Task:" in prompt and "exactly one" in prompt, name
    assert "Output format" in prompt and '"category"' in prompt, name

# The six worked examples must not occur, as TEXT, in the evaluation sample (ticket ids do not matter).
examples = re.findall(r'^Ticket: "(.*)"\nAnswer: \{"category": "(\w+)"\}', few_prompt, flags=re.MULTILINE)
assert len(examples) == 6, f"expected 6 worked examples, found {len(examples)}"
assert sorted(label for _, label in examples) == sorted(TRIAGE_LABELS), "one example per category"
overlap = [text for text, _ in examples if text in eval_texts]
assert not overlap, f"few-shot example texts occur in the evaluation sample: {overlap}"
print("Few-shot example texts are disjoint from the evaluation sample (asserted); examples:")
for text, label in examples:
    print(f"   {label}: {text!r}")


def evaluate(prompt):
    preds, raws = [], []
    for text in eval_tickets["text"]:
        label, raw = classify_ticket(text, prompt, llm)
        preds.append(label)
        raws.append(raw)
    truth = eval_tickets["category"].tolist()
    invalid = sum(p is None for p in preds)                               # unparsable or invalid output
    accuracy = sum(p == t for p, t in zip(preds, truth)) / len(truth)     # invalid counts as wrong
    matrix = pd.DataFrame(0, index=TRIAGE_LABELS, columns=TRIAGE_LABELS)  # rows true, columns predicted
    for p, t in zip(preds, truth):
        if p is not None:
            matrix.loc[t, p] += 1
    per_class = []
    for c in TRIAGE_LABELS:
        tp = int(matrix.loc[c, c])
        predicted = int(matrix[c].sum())
        actual = sum(t == c for t in truth)                                # invalid outputs are misses
        per_class.append((c, tp / predicted if predicted else 0.0, tp / actual if actual else 0.0, actual))
    return dict(accuracy=accuracy, invalid=invalid, matrix=matrix, per_class=per_class, preds=preds)


results = {"zero-shot": evaluate(zero_prompt), "few-shot": evaluate(few_prompt)}
for name, res in results.items():
    print(f"{name}: accuracy {res['accuracy']:.2%}, invalid outputs {res['invalid']} "
          f"({res['invalid'] / 100:.0%})")
    print("   per-class precision / recall: " + ", ".join(
        f"{c} {p:.2f}/{r:.2f}" for c, p, r, _ in res["per_class"]))

report += [
    "## Task 1: prompt-engineered ticket triage\n",
    "Two prompt templates, `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`, each contain "
    "a role (ticket triage assistant), the task, the six allowed labels, the constraint of exactly one "
    "label and the required output format (JSON with one key, `category`). The few-shot prompt adds six "
    "worked examples, one per category. Their ticket texts were compared as strings with the 100 "
    "evaluation tickets and an assertion confirms that none occurs there (ticket ids are irrelevant "
    "because the 600 tickets share only 172 distinct texts).\n",
    "`classify_ticket(text, prompt)` decodes greedily (`do_sample=False`, no temperature), parses the "
    "JSON, validates that the label is one of the six, and counts an unparsable or invalid output as an "
    "error. Evaluation uses exactly the 100 tickets from `tickets.sample(100, random_state=42)`.\n",
]
for name, res in results.items():
    report += [f"### {name} prompt\n",
               f"Accuracy **{res['accuracy']:.2%}**; invalid-output rate **{res['invalid'] / 100:.0%}** "
               f"({res['invalid']} of 100 outputs unparsable or not one of the six labels, counted as errors).\n"]
    report += md_table(["Class", "Precision", "Recall", "Tickets"],
                       [(c, f"{p:.3f}", f"{r:.3f}", n) for c, p, r, n in res["per_class"]]) + [""]
    report += ["Confusion matrix (rows = true class, columns = predicted class; invalid outputs are not "
               "in the matrix):\n"]
    report += md_table(["true \\ predicted"] + TRIAGE_LABELS,
                       [[c] + [int(res["matrix"].loc[c, p]) for p in TRIAGE_LABELS]
                        for c in TRIAGE_LABELS]) + [""]
d_acc = results["few-shot"]["accuracy"] - results["zero-shot"]["accuracy"]
d_inv = results["few-shot"]["invalid"] - results["zero-shot"]["invalid"]
report += [
    "**What the few-shot examples changed (one paragraph, rewrite in your own words):** [Draft: the "
    f"few-shot prompt changed accuracy by {d_acc:+.1%} and the number of invalid outputs by {d_inv:+d}. "
    + ("The stub ignores the prompt examples, so both prompts give identical results; run with the real "
       "model to see the effect of the examples." if llm.is_stub else
       "Describe which classes improved or got worse in the confusion matrices and whether the examples "
       "made the output format more reliable.") + "]\n",
]

# ============================================================ TASK 2: retrieval index
from app.retrieval import COLLECTION, CHROMA_PATH, build_index, recursive_split   # noqa: E402

index = build_index()
docs = index.docs
emb = index.embedder
print(f"Embedding model: {emb.name}; vector dimension {emb.dim} (asserted); "
      f"all {len(docs)} vectors have unit length within 1e-6 (asserted)")

max_text = max(len(d["text"]) for d in docs)
max_indexed = max(len(d["indexed"]) for d in docs)
chunks_text = [len(recursive_split(d["text"], 300)) for d in docs]
chunks_indexed = [len(recursive_split(d["indexed"], 300)) for d in docs]
assert all(n == 1 for n in chunks_text + chunks_indexed), "a document was split into several chunks"
print(f"Longest document: {max_text} characters (policy text alone), {max_indexed} characters "
      f"(indexed string '<doc_id>: <text>'); a recursive splitter with chunk size 300 gives "
      f"{sum(chunks_text)} chunks from {len(docs)} documents (text) and {sum(chunks_indexed)} (indexed string)")
print(f"Chroma collection '{COLLECTION}' in {CHROMA_PATH}/ (cosine distance): count = {index.collection.count()}")
filtered = index.dense("How do I get a refund?", k=3, where={"category": "RF"})
print("Metadata-filtered query (category = RF):")
for h in filtered:
    print(f"   {h['doc_id']}  distance {h['distance']:.4f}  similarity {h['similarity']:.4f}")
categories = sorted({d["category"] for d in docs})

report += [
    "## Task 2: retrieval index\n",
    f"The corpus is `data/help_center.json` ({len(docs)} policy documents). Each document is indexed as "
    "the string `\"<doc_id>: <text>\"` (for example "
    f"`{docs[0]['indexed'][:60]}...`) for every retriever and for the guardrail of task 4, because "
    "customers quote policy identifiers and the identifier is part of what they search for.\n",
    f"**Embeddings.** Model: {emb.name}"
    + (" (the sentence-embedding model could not be loaded, so TF-IDF vectors with cosine similarity "
       "are the dense stand-in)" if emb.is_fallback else "")
    + f". The same model embeds documents and queries, with normalised embeddings. Assertions confirm "
    f"that the vector dimension is {emb.dim} and that every vector has unit length (within 1e-6).\n",
    "**Chunking.** Longest document length in characters:\n",
] + md_table(["What is measured", "Longest length (characters)"],
             [("Policy text alone", max_text), ("Indexed string `<doc_id>: <text>`", max_indexed)]) + [
    "",
    f"A recursive character splitter with chunk size 300 leaves all {len(docs)} documents as a single "
    "chunk, both for the policy text alone and for the indexed string, so one document is one chunk. "
    "Splitting would only damage these policies: each one is a short, self-contained rule (a condition "
    "and its consequence), and cutting it in two would separate the condition from the consequence or "
    "the identifier from its policy.\n",
    f"**Chroma collection.** `{COLLECTION}`, persisted in `{CHROMA_PATH}/` (listed in `.gitignore`; "
    "`scripts/partD_build_index.py` rebuilds it with one command), created with cosine distance "
    "(`configuration={\"hnsw\": {\"space\": \"cosine\"}}`). Metadata per document: `category`, the two "
    f"letters after `ZPOL-` ({', '.join(categories)}). Chroma returns a distance, and for the cosine "
    "collection similarity = 1 - distance. **Collection count: "
    f"{index.collection.count()}.**\n",
    "**Metadata-filtered query** (`where={\"category\": \"RF\"}`, query \"How do I get a refund?\"), only "
    "refund policies are searched:\n",
] + md_table(["Document", "Distance", "Similarity (1 - distance)"],
             [(h["doc_id"], f"{h['distance']:.4f}", f"{h['similarity']:.4f}") for h in filtered]) + [""]

