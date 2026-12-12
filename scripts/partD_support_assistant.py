"""Part D: support assistant (triage, retrieval, guardrails, evaluation).
Run from the repo root:   python scripts/partD_support_assistant.py
Built step by step.  Step 1 = task 1 (ticket triage).   Every random seed is 42.
The report is written when the script ends, so new blocks are simply added at the END.
"""
import atexit
import os
import re
import sys
import json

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


# ============================================================ TASK 3: four retrievers over the golden set
from app.retrieval import CrossEncoderReranker, reciprocal_rank_fusion, tokenize  # noqa: E402

with open("data/golden_set.json", encoding="utf-8") as fh:
    golden = json.load(fh)
print(f"Golden questions: {len(golden)}")

cross = CrossEncoderReranker()
print(f"Cross-encoder: {cross.name}")

RETRIEVERS = ["(a) dense", "(b) BM25", "(c) hybrid (RRF, k=60)", "(d) hybrid + cross-encoder"]


def rank_of(doc_id, ranked_ids):
    """1-indexed rank of doc_id in ranked_ids, or None ('miss') if it is outside the top 10."""
    return ranked_ids.index(doc_id) + 1 if doc_id in ranked_ids else None


rows = []                       # one row per golden question: {question, expected, ranks: {retriever: rank}}
for item in golden:
    q, expected = item["question"], item["expected_doc_id"]
    dense_ids = index.dense_rank(q, k=10)
    bm25_ids = index.bm25_rank(q, k=10)
    hybrid_ids = reciprocal_rank_fusion(dense_ids, bm25_ids, k=60)[:10]
    cross_ids = cross.rerank(q, hybrid_ids, index.by_id)
    ranked = {RETRIEVERS[0]: dense_ids, RETRIEVERS[1]: bm25_ids,
              RETRIEVERS[2]: hybrid_ids, RETRIEVERS[3]: cross_ids}
    ranks = {name: rank_of(expected, ids) for name, ids in ranked.items()}
    rows.append({"question": q, "expected": expected, "ranks": ranks, "ranked": ranked})

print(f"{'question':<60} {'expected':<12}" + "".join(f"{r.split(')')[0]+')':>10}" for r in RETRIEVERS))
for row in rows:
    cells = "".join(f"{(row['ranks'][r] if row['ranks'][r] else 'miss'):>10}" for r in RETRIEVERS)
    print(f"{row['question'][:58]:<60} {row['expected']:<12}{cells}")


def hit_rate_at_3(name):
    return sum(1 for r in rows if r["ranks"][name] is not None and r["ranks"][name] <= 3) / len(rows)


def mrr(name):
    return sum((1.0 / r["ranks"][name]) if r["ranks"][name] else 0.0 for r in rows) / len(rows)


metrics = {name: (hit_rate_at_3(name), mrr(name)) for name in RETRIEVERS}
print("Retriever                        Hit Rate@3   MRR")
for name, (hr, m) in metrics.items():
    print(f"{name:<32}  {hr:.3f}      {m:.3f}")

# ---- failure analysis: questions no retriever places inside the top 3; else the two hardest.
def badness(row):
    return max(row["ranks"][r] if row["ranks"][r] else 11 for r in RETRIEVERS)


no_top3 = [r for r in rows if all(r["ranks"][n] is None or r["ranks"][n] > 3 for n in RETRIEVERS)]
chosen = no_top3 if no_top3 else sorted(rows, key=badness, reverse=True)[:2]
print(f"Questions with no retriever inside the top 3: {len(no_top3)}; analysing "
      f"{'that' if len(chosen) == 1 else 'these'} {len(chosen)} question(s)"
      + ("" if no_top3 else " (the two hardest, by worst retriever rank)"))

analyses = []
for row in chosen:
    q, expected = row["question"], row["expected"]
    expected_terms = set(tokenize(index.by_id[expected]["indexed"]))
    query_terms = set(tokenize(q))
    overlap = query_terms & expected_terms
    dense_r = row["ranks"]["(a) dense"]
    bm25_r = row["ranks"]["(b) BM25"]
    # heuristic: BM25 much worse than dense -> vocabulary mismatch (no shared words, needs meaning);
    # dense much worse than BM25 (or no exact-term overlap at all) -> a missing exact term/keyword cue.
    bm25_rank_num = bm25_r if bm25_r else 11
    dense_rank_num = dense_r if dense_r else 11
    cause = ("vocabulary mismatch (little or no exact-word overlap with the expected policy, so "
             "keyword search struggles)" if bm25_rank_num > dense_rank_num
             else "a missing exact term (the query lacks a distinctive word or identifier the "
             "expected policy uses, so semantic search alone ranks it low)")
    fixer = next((n for n in RETRIEVERS if row["ranks"][n] is not None and row["ranks"][n] <= 3), None)
    analyses.append(dict(question=q, expected=expected, ranks=row["ranks"], overlap=sorted(overlap),
                         cause=cause, fixer=fixer))
    print(f"  Q: {q!r}  expected {expected}  ranks {row['ranks']}  shared terms {sorted(overlap)}  "
          f"fixed by: {fixer or 'none'}")

report += [
    "## Task 3: retrieval strategies and measurement\n",
    f"Four retrievers were run over all {len(golden)} golden questions, each returning its top 10 "
    "documents: (a) dense (cosine similarity on the embeddings of task 2); (b) BM25 keyword retrieval "
    "(own implementation: term frequency, inverse document frequency, length normalisation, "
    "k1=1.5, b=0.75) over tokens from a letters-and-digits regular expression, so `ZPOL-GC-04` becomes "
    "`zpol`, `gc`, `04`; (c) hybrid, reciprocal rank fusion of the two rankings with k=60; (d) the "
    f"hybrid ranking re-ordered by a cross-encoder ({cross.name}).\n",
    "**Rank table** (the rank at which `expected_doc_id` appears in each retriever's top 10, or "
    "\"miss\" if it is absent):\n",
    "| Question | Expected | (a) dense | (b) BM25 | (c) hybrid | (d) hybrid+cross |",
    "|---|---|---|---|---|---|",
] + [f"| {r['question']} | {r['expected']} | " +
     " | ".join(str(r['ranks'][n]) if r['ranks'][n] else "miss" for n in RETRIEVERS) + " |"
     for r in rows] + [
    "",
    "**Hit Rate@3 and Mean Reciprocal Rank, computed from the table above:**\n",
    "| Retriever | Hit Rate@3 | MRR |",
    "|---|---|---|",
] + [f"| {name} | {metrics[name][0]:.3f} | {metrics[name][1]:.3f} |" for name in RETRIEVERS] + [
    "",
    f"**Failure analysis** ({len(no_top3)} question(s) with no retriever inside the top 3"
    + ("; analysing the two hardest instead" if not no_top3 else "") + "):\n",
] + [
    f"- **{a['question']!r}** (expected `{a['expected']}`): ranks "
    + ", ".join(f"{n.split(')')[0]+')'}: {a['ranks'][n] or 'miss'}" for n in RETRIEVERS)
    + f". Shared terms with the expected policy: {', '.join(a['overlap']) or 'none'}. "
    f"Likely cause: {a['cause']}. "
    + (f"Fixed by **{a['fixer']}** (ranks it in the top 3)." if a['fixer']
       else "**No retriever fixes this** within the top 3; a query rewrite that uses the policy's own "
       "wording, or an alias list mapping the customer's phrasing to the right terms, would help.")
    for a in analyses
] + [""]

# ============================================================ TASK 4: grounded answers + threshold guardrail
from app.retrieval import REFUSAL_TEXT, answer, dense_top_similarity  # noqa: E402
from app.triage import load_prompt as _load_prompt  # noqa: E402

with open("data/oos_questions.json", encoding="utf-8") as fh:
    oos_questions = json.load(fh)
n_near = sum(1 for q in oos_questions if q["domain"] == "near")
n_far = sum(1 for q in oos_questions if q["domain"] == "far")
assert len(oos_questions) == 8 and n_near >= 3 and n_far >= 3, "need 8 OOS questions, >=3 near, >=3 far"
print(f"Out-of-scope questions: {len(oos_questions)} ({n_near} near-domain, {n_far} far-domain)")

rag_prompt = _load_prompt("prompts/rag_answer.txt")
assert "{context}" in rag_prompt and "{question}" in rag_prompt, "rag_answer.txt missing placeholders"
assert "policy assistant" in rag_prompt and "Answer using the context below" in rag_prompt, \
    "rag_answer.txt missing the role or the instruction"

# "Best retriever from task 3": chosen programmatically by Hit Rate@3, tie-broken by MRR.
best_retriever = max(metrics, key=lambda n: (metrics[n][0], metrics[n][1]))
print(f"Best retriever from task 3 (by Hit Rate@3, then MRR): {best_retriever} "
      f"(Hit Rate@3={metrics[best_retriever][0]:.3f}, MRR={metrics[best_retriever][1]:.3f})")

golden_sims = [dense_top_similarity(index, g["question"]) for g in golden]
oos_sims = [dense_top_similarity(index, q["question"]) for q in oos_questions]
print("Dense top-1 similarity, golden questions:  " + ", ".join(f"{s:.3f}" for s in golden_sims))
print("Dense top-1 similarity, OOS questions:     " + ", ".join(f"{s:.3f}" for s in oos_sims))

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
sweep_rows = []
for t in THRESHOLDS:
    golden_answered = sum(1 for s in golden_sims if s >= t)
    oos_refused = sum(1 for s in oos_sims if s < t)
    combined = (golden_answered + oos_refused) / (len(golden_sims) + len(oos_sims))
    sweep_rows.append((t, golden_answered / len(golden_sims), oos_refused / len(oos_sims), combined))

print(f"{'threshold':>9}  {'golden answered':>15}  {'oos refused':>11}  {'combined rate':>13}")
for t, ga, orr, c in sweep_rows:
    print(f"{t:>9.2f}  {ga:>15.3f}  {orr:>11.3f}  {c:>13.3f}")

best_t = max(sweep_rows, key=lambda r: (r[3], -r[0]))[0]          # highest combined; ties -> lower threshold
best_row = next(r for r in sweep_rows if r[0] == best_t)
print(f"Chosen threshold: {best_t:.2f} (combined correct-behaviour rate {best_row[3]:.3f})")

# Demonstrate answer() on three example questions at the chosen threshold.
demo_examples = [("golden", golden[0]["question"]), ("near-domain OOS", oos_questions[0]["question"]),
                 ("far-domain OOS", oos_questions[n_near]["question"])]
demo_results = []
for kind, q in demo_examples:
    res = answer(q, index, cross, llm, rag_prompt, best_retriever, best_t)
    demo_results.append((kind, q, res))
    print(f"[{kind}] {q!r} -> similarity {res['dense_similarity']:.3f}, "
          f"{'REFUSED' if res['refused'] else 'answered'}: {res['answer'][:100]!r}")

report += [
    "## Task 4: grounded answers and a similarity-threshold guardrail\n",
    "`prompts/rag_answer.txt` is an augmented prompt with a role (policy assistant), the instruction "
    "\"Answer using the context below. If the answer is not in the context, say you don't know\", the "
    "retrieved context and the question. `answer(question)` retrieves context with the best retriever "
    f"from task 3, chosen programmatically by Hit Rate@3 then MRR: **{best_retriever}**.\n",
    f"`data/oos_questions.json` holds {len(oos_questions)} questions of my own that no policy document "
    f"can answer: {n_near} near-domain (food-delivery vocabulary, but outside the corpus) and {n_far} "
    "far-domain.\n",
    "**Guardrail.** If the top dense cosine similarity (1 - distance from the cosine Chroma collection) "
    f"is below the threshold, `answer()` returns exactly `\"{REFUSAL_TEXT}\"` without generating.\n",
    "**Dense top-1 similarity for every question:**\n",
    "| Golden questions (16) | OOS questions (8) |",
    "|---|---|",
    f"| {', '.join(f'{s:.3f}' for s in golden_sims)} | {', '.join(f'{s:.3f}' for s in oos_sims)} |\n",
    "**Threshold sweep** (golden-answered share, OOS-refused share, and the combined correct-behaviour "
    "rate = (golden questions answered + OOS questions refused) / 24):\n",
    "| Threshold | Golden answered | OOS refused | Combined rate |",
    "|---|---|---|---|",
] + [f"| {t:.2f} | {ga:.3f} | {orr:.3f} | {c:.3f} |" for t, ga, orr, c in sweep_rows] + [
    "",
    f"**Chosen threshold: {best_t:.2f}** (highest combined rate, {best_row[3]:.3f}; ties would be broken "
    "by choosing the lower threshold).\n",
    "**Why too high or too low is harmful (rewrite in your own words):** [A threshold that is too low "
    "lets the guardrail pass almost anything through, so out-of-scope questions get an improvised answer "
    "instead of a refusal, which risks inventing policy that does not exist. A threshold that is too "
    "high refuses genuine policy questions whose wording happens not to match the corpus closely, so "
    "customers with a real, answerable question are turned away.]\n",
    "**Three example calls to `answer()` at the chosen threshold:**\n",
    "| Kind | Question | Similarity | Outcome | Answer (first 100 characters) |",
    "|---|---|---|---|---|",
] + [f"| {kind} | {q} | {res['dense_similarity']:.3f} | {'refused' if res['refused'] else 'answered'} | "
     f"{res['answer'][:100].replace(chr(10), ' ')} |" for kind, q, res in demo_results] + [""]