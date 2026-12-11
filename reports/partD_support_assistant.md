# Part D: support assistant

**Language model used for this run:** Qwen/Qwen2.5-0.5B-Instruct.

## Task 1: prompt-engineered ticket triage

Two prompt templates, `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`, each contain a role (ticket triage assistant), the task, the six allowed labels, the constraint of exactly one label and the required output format (JSON with one key, `category`). The few-shot prompt adds six worked examples, one per category. Their ticket texts were compared as strings with the 100 evaluation tickets and an assertion confirms that none occurs there (ticket ids are irrelevant because the 600 tickets share only 172 distinct texts).

`classify_ticket(text, prompt)` decodes greedily (`do_sample=False`, no temperature), parses the JSON, validates that the label is one of the six, and counts an unparsable or invalid output as an error. Evaluation uses exactly the 100 tickets from `tickets.sample(100, random_state=42)`.

### zero-shot prompt

Accuracy **67.00%**; invalid-output rate **0%** (0 of 100 outputs unparsable or not one of the six labels, counted as errors).

| Class | Precision | Recall | Tickets |
|---|---|---|---|
| delivery_delay | 0.581 | 1.000 | 18 |
| refund | 0.000 | 0.000 | 13 |
| wrong_item | 0.867 | 0.722 | 18 |
| payment_failure | 0.500 | 0.783 | 23 |
| food_quality | 1.000 | 0.867 | 15 |
| account | 1.000 | 0.385 | 13 |

Confusion matrix (rows = true class, columns = predicted class; invalid outputs are not in the matrix):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 0 | 0 | 13 | 0 | 0 |
| wrong_item | 5 | 0 | 13 | 0 | 0 | 0 |
| payment_failure | 5 | 0 | 0 | 18 | 0 | 0 |
| food_quality | 0 | 0 | 2 | 0 | 13 | 0 |
| account | 3 | 0 | 0 | 5 | 0 | 5 |

### few-shot prompt

Accuracy **87.00%**; invalid-output rate **0%** (0 of 100 outputs unparsable or not one of the six labels, counted as errors).

| Class | Precision | Recall | Tickets |
|---|---|---|---|
| delivery_delay | 1.000 | 0.611 | 18 |
| refund | 1.000 | 0.692 | 13 |
| wrong_item | 0.692 | 1.000 | 18 |
| payment_failure | 0.846 | 0.957 | 23 |
| food_quality | 1.000 | 0.933 | 15 |
| account | 0.929 | 1.000 | 13 |

Confusion matrix (rows = true class, columns = predicted class; invalid outputs are not in the matrix):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 11 | 0 | 7 | 0 | 0 | 0 |
| refund | 0 | 9 | 0 | 4 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 22 | 0 | 1 |
| food_quality | 0 | 0 | 1 | 0 | 14 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

**What the few-shot examples changed (one paragraph, rewrite in your own words):** [Draft: the few-shot prompt changed accuracy by +20.0% and the number of invalid outputs by +0. Describe which classes improved or got worse in the confusion matrices and whether the examples made the output format more reliable.]

## Task 2: retrieval index

The corpus is `data/help_center.json` (18 policy documents). Each document is indexed as the string `"<doc_id>: <text>"` (for example `ZPOL-RF-01: Refunds for wrong or missing items are approved ...`) for every retriever and for the guardrail of task 4, because customers quote policy identifiers and the identifier is part of what they search for.

**Embeddings.** Model: all-MiniLM-L6-v2. The same model embeds documents and queries, with normalised embeddings. Assertions confirm that the vector dimension is 384 and that every vector has unit length (within 1e-6).

**Chunking.** Longest document length in characters:

| What is measured | Longest length (characters) |
|---|---|
| Policy text alone | 130 |
| Indexed string `<doc_id>: <text>` | 142 |

A recursive character splitter with chunk size 300 leaves all 18 documents as a single chunk, both for the policy text alone and for the indexed string, so one document is one chunk. Splitting would only damage these policies: each one is a short, self-contained rule (a condition and its consequence), and cutting it in two would separate the condition from the consequence or the identifier from its policy.

**Chroma collection.** `help_center`, persisted in `chroma_store/` (listed in `.gitignore`; `scripts/partD_build_index.py` rebuilds it with one command), created with cosine distance (`configuration={"hnsw": {"space": "cosine"}}`). Metadata per document: `category`, the two letters after `ZPOL-` (AC, DL, GC, PR, PY, QL, RF, RP, SF). Chroma returns a distance, and for the cosine collection similarity = 1 - distance. **Collection count: 18.**

**Metadata-filtered query** (`where={"category": "RF"}`, query "How do I get a refund?"), only refund policies are searched:

| Document | Distance | Similarity (1 - distance) |
|---|---|---|
| ZPOL-RF-01 | 0.5312 | 0.4688 |
| ZPOL-RF-02 | 0.5548 | 0.4452 |
| ZPOL-RF-03 | 0.5973 | 0.4027 |
