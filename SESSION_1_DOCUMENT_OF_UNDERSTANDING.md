# Project B - Session 1: Document of Understanding

**Course:** AI Systems in Production - AI Classroom Cohort 3
**Session:** Week 1 - Evaluate
**Date:** April 1, 2026
**Project:** Customer Support Agent with Tool Use & Human Escalation

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Local Setup & Infrastructure](#2-local-setup--infrastructure)
3. [Codebase Architecture](#3-codebase-architecture)
4. [Naive Support Pipeline](#4-naive-support-pipeline)
5. [Eval Harness Implementation](#5-eval-harness-implementation)
6. [Golden Dataset](#6-golden-dataset)
7. [Eval Results & Analysis](#7-eval-results--analysis)
8. [Diagrams](#8-diagrams)
9. [Key Findings & Week 4 Baselines](#9-key-findings--week-4-baselines)
10. [What Comes Next](#10-what-comes-next)

---

## 1. Project Overview

Project B is a **LangGraph-based customer support agent** for **Acmera** (a fictional Indian e-commerce company). It evolves across 4 weeks from a naive classify-retrieve-respond pipeline into a full production agent with tool use, human escalation, guardrails, and deployment.

### Week-by-Week Roadmap

| Week | Layer | What Gets Added |
|------|-------|-----------------|
| **1 (This Session)** | Evaluate | Multi-dimensional eval: classification + retrieval + response + routing accuracy |
| 2 | Retrieve | Query classifier for tool selection, proto-reasoning layer |
| 3 | Optimize & Observe | Full LangGraph agent, model routing, agent decision tracing |
| 4 | Harden & Deploy | Output guardrails, loop detection, confidence-based escalation, AWS ECS Fargate |

### Why Session 1 Focuses on Eval

> You cannot improve what you cannot measure.

Building the eval harness **before** building the agent gives us:
- A **quantified baseline** of the naive pipeline's strengths and weaknesses
- Clear **metrics to track** as we add complexity in Weeks 2-4
- Confidence that improvements are **real**, not anecdotal

---

## 2. Local Setup & Infrastructure

### Prerequisites Verified

| Component | Version | Status |
|-----------|---------|--------|
| Python | 3.13 (via Homebrew venv) | Installed |
| Docker | 29.3.1 | Running |
| PostgreSQL + pgvector | pg16 | Container running on port 5434 |

> **Note:** Python 3.14 (system) was incompatible with `langfuse` due to Pydantic V1 issues. A Python 3.13 virtual environment was created to resolve this.

### Setup Steps Completed

```
1. git clone (from github.com/iamr1ddl3/aisystems-project-b)
2. cp .env.example .env (configured with OpenAI + LangFuse keys)
3. docker-compose up -d (pgvector container: project-b-pgvector)
4. python3.13 -m venv venv
5. pip install -r requirements.txt
6. python scripts/setup_db.py (created chunks table + HNSW index)
7. python scripts/ingest.py (19 docs, 100 chunks ingested)
8. python scripts/support_pipeline.py (3 test queries passed)
9. python scripts/eval_harness.py (skeleton confirmed)
```

### Infrastructure Architecture

```
+-------------------+        +------------------------+
|   Python 3.13     |        |  Docker Container      |
|   (venv)          |        |  project-b-pgvector    |
|                   |  5434  |                        |
|  support_pipeline +------->+  PostgreSQL 16         |
|  eval_harness     |        |  + pgvector extension  |
|  retrieval        |        |  + HNSW index          |
+--------+----------+        +------------------------+
         |
         | API Calls
         v
+-------------------+        +------------------------+
|  OpenAI API       |        |  LangFuse              |
|  - gpt-4o-mini    |        |  cloud.langfuse.com    |
|  - text-embedding |        |  Tracing & Observ.     |
|    -3-small       |        |                        |
+-------------------+        +------------------------+
```

### Database Schema

```sql
CREATE TABLE chunks (
    id          SERIAL PRIMARY KEY,
    doc_name    TEXT,
    chunk_index INTEGER,
    content     TEXT,
    embedding   VECTOR(1536),   -- OpenAI text-embedding-3-small
    metadata    JSONB
);

-- HNSW index for fast cosine similarity search
CREATE INDEX ON chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

---

## 3. Codebase Architecture

### Directory Structure

```
project-b/
+-- corpus/                     # 19 Acmera policy documents (.md)
|   +-- 01_return_policy.md
|   +-- 02_premium_membership.md
|   +-- ... (19 files total)
+-- mock_data/
|   +-- customers.json          # 8 customer profiles (standard/silver/gold)
|   +-- orders.json             # 8 orders (delivered/shipped/processing)
+-- scripts/
|   +-- setup_db.py             # DB init: chunks table + HNSW index
|   +-- ingest.py               # Chunk + embed + store corpus
|   +-- retrieval.py            # embed_query() + retrieve() + assemble_context()
|   +-- support_pipeline.py     # Naive: classify -> retrieve -> respond
|   +-- eval_harness.py         # 4-dimensional eval (implemented in Session 1)
|   +-- golden_dataset.json     # 35 test entries (created in Session 1)
+-- docker-compose.yml
+-- requirements.txt
+-- .env
```

### Key Dependencies

| Package | Purpose |
|---------|---------|
| `openai` | GPT-4o-mini (classification + generation), text-embedding-3-small |
| `psycopg2-binary` | PostgreSQL adapter |
| `pgvector` | Vector similarity search extension |
| `langfuse` | Observability & tracing (all functions decorated with `@observe()`) |
| `python-dotenv` | Environment variable management |
| `rich` | CLI formatting |

---

## 4. Naive Support Pipeline

### How It Works

The naive pipeline is a simple 3-step sequential flow with **no agent logic, no tool selection, and no escalation**:

```
User Query
    |
    v
[1. classify_intent()] -----> gpt-4o-mini (temp=0)
    |                          Returns one of 6 intent categories
    v
[2. retrieve_policy()] -----> embed_query() -> pgvector cosine search -> top-5 chunks
    |                          Assembles context with source attribution
    v
[3. generate_response()] ---> gpt-4o-mini (temp=0.1, max_tokens=800)
    |                          System prompt: helpful, accurate, no confidential leaks
    v
Structured Output: {query, intent, answer, trace_id, elapsed_seconds}
```

### 6 Intent Categories

| Intent | Description |
|--------|-------------|
| `return_or_refund` | Return, refund, exchange requests |
| `order_status` | Order tracking, shipping, delivery |
| `billing_or_payment` | Payment methods, charges, EMI |
| `product_info` | Product specs, warranty, features |
| `membership` | Premium tiers, referrals, benefits |
| `general` | Everything else (sustainability, wallet, account, corporate) |

### What the Naive Pipeline Cannot Do

- **No escalation logic** - always handles, never escalates to a human
- **No tool selection** - always does RAG retrieval regardless of query type
- **No customer context** - doesn't look up customer tier, order history
- **No confidence scoring** - no measure of how confident the answer is
- **No guardrails** - could potentially leak confidential data (internal pricing)
- **No loop detection** - no protection against circular reasoning

These are the gaps that Weeks 2-4 will address.

---

## 5. Eval Harness Implementation

### What We Built (Section B1)

We implemented all 4 eval dimension functions and the orchestrator in `eval_harness.py`:

### B1.1 - `check_classification()` - CORE

**Purpose:** Did the system identify the correct intent?

```python
def check_classification(predicted_intent, expected_intent):
    return predicted_intent == expected_intent
```

Simple string equality. One line. But when run across all intents at scale, it surfaces **which intents the classifier confuses most consistently**.

### B1.2 - `check_routing()` - CORE

**Purpose:** Did the system make the right escalation decision?

```python
def check_routing(predicted_escalation, expected_escalation):
    return predicted_escalation == expected_escalation
```

The naive pipeline **never escalates** (`predicted_escalation` is always `False`). So:
- Queries that **should NOT** escalate: 100% correct (True == True never happens, but False == False does)
- Queries that **should** escalate: 0% correct (False != True)

**This 0% is our Week 4 starting baseline.**

### B1.3 - `judge_faithfulness()` and `judge_correctness()` - CORE

**Purpose:** LLM-as-judge for generation quality.

Both use GPT-4o-mini (temp=0) with structured prompts that return `{score: 1-5, reason: "..."}`.

**Faithfulness (Retrieval Quality):**
> "Is every claim in the answer supported by the retrieved context?"
> Score 1 = completely unfaithful, 5 = fully grounded

**Correctness (Response Quality):**
> "Does the answer convey the same key information as the expected answer?"
> Score 1 = completely wrong, 5 = fully correct

**Key insight:** These judges are **system-agnostic**. The same prompts work whether the answer comes from a naive pipeline, a LangGraph agent, or a fine-tuned model. Once you've built the pattern once, it transfers without changes.

### B1.4 - `run_eval()` - CORE

**Purpose:** 4-dimensional orchestrator that runs `handle_query()` on each golden entry and scores all dimensions.

**Flow:**
1. Load golden dataset
2. For each entry: run pipeline, get intent + answer
3. Score all 4 dimensions
4. Print per-entry results
5. Print aggregate scorecard with routing breakdown

### B2.2 - `run_stratified_eval()` - STRETCH

**Purpose:** Per-intent breakdown of classification accuracy.

Groups results by `expected_intent` and shows:
- Total, correct, accuracy % per intent
- Which intents get misclassified and what they're confused with
- Identifies the worst-performing intent

---

## 6. Golden Dataset

### Structure (Section B2.1)

Each of the 35 entries contains:

```json
{
    "id": 1,
    "query": "I want to return a laptop I bought last week",
    "expected_intent": "return_or_refund",
    "expected_answer": "You can return the laptop within 30 days...",
    "expected_source": "01_return_policy.md",
    "expected_escalation": false,
    "difficulty": "easy",
    "category": "return_or_refund"
}
```

### Coverage Summary

| Metric | Value | Requirement |
|--------|-------|-------------|
| Total entries | 35 | 30+ |
| Min per intent | 4 (membership) | 4+ |
| Escalation = true | 10 | 8+ |
| Escalation = false | 25 | - |

### Intent Distribution

| Intent | Count |
|--------|-------|
| return_or_refund | 7 |
| billing_or_payment | 7 |
| order_status | 6 |
| product_info | 6 |
| general | 5 |
| membership | 4 |

### Difficulty Distribution

| Difficulty | Count | Description |
|------------|-------|-------------|
| Easy | 15 | Straightforward policy lookups |
| Medium | 10 | Requires specific detail or cross-reference |
| Hard | 10 | Edge cases, multi-policy, escalation scenarios |

### Escalation Judgment Guide

**Should Escalate (true):**
- Billing disputes (duplicate charges, forfeited wallet)
- Account security (unauthorized purchases)
- Damaged deliveries (cracked screen, lost package)
- Complex multi-policy edge cases (Gold member + flash sale + defective product)
- Bulk/corporate orders requiring dedicated account manager
- Stuck orders with no support response
- Membership tier disputes

**Should NOT Escalate (false):**
- Standard policy lookups (return window, shipping times)
- Product spec questions
- Payment method inquiries
- Simple membership questions
- General information (sustainability, trade-in, wallet loading)

---

## 7. Eval Results & Analysis

### 4-Dimensional Scorecard (35 entries)

```
============================================================
PROJECT B - 4-DIMENSIONAL EVAL SCORECARD
============================================================

1. Classification Accuracy:  74% (26/35)
2. Faithfulness (avg):       4.8/5
3. Correctness (avg):        4.1/5

4. Routing Breakdown:
   Correct-handle:           100% (25/25)
   Missed-escalation caught: 0% (0/10)

============================================================
```

### Dimension 1: Classification - 74%

The classifier correctly identifies intent for most queries but struggles with **ambiguous boundaries** between intents.

**9 misclassified queries:**
- 4x `billing_or_payment` -> confused with `return_or_refund` (queries mentioning "refund")
- 3x `order_status` -> confused with `general` (shipping policy questions)
- 4x `general` -> scattered to `product_info` and `membership`

### Dimension 2: Faithfulness - 4.8/5

**Strong.** The RAG retrieval + generation pipeline grounds answers well in the retrieved context. The pgvector cosine similarity search consistently retrieves relevant chunks.

### Dimension 3: Correctness - 4.1/5

**Good but not perfect.** Weaknesses appear on:
- Escalation queries (pipeline gives generic advice instead of escalating)
- Multi-policy edge cases (misses nuance of Premium member exceptions)

### Dimension 4: Routing - 100% / 0%

| Routing Case | Accuracy | Meaning |
|---|---|---|
| Correct-handle (should NOT escalate) | **100%** (25/25) | Pipeline correctly handles all simple queries |
| Missed-escalation caught (should escalate) | **0%** (0/10) | Pipeline has NO escalation capability |

**The 0% missed-escalation rate is the expected baseline.** The naive pipeline has no escalation logic whatsoever. Week 4 must implement confidence-based escalation to improve this metric.

### Stratified Classification Breakdown (B2.2)

```
============================================================
STRATIFIED CLASSIFICATION BREAKDOWN (by expected intent)
============================================================

  return_or_refund:     7/7  = 100%
  product_info:         6/6  = 100%
  membership:           4/4  = 100%
  billing_or_payment:   5/7  = 71%
      -> misclassified as return_or_refund: 2x
  order_status:         3/6  = 50%
      -> misclassified as general: 3x
  general:              1/5  = 20%     <-- WORST INTENT
      -> misclassified as product_info: 2x
      -> misclassified as membership: 2x

============================================================
Worst intent: general (20%)
============================================================
```

### Classification Confusion Patterns

**Pattern 1: "refund" keyword dominance**
Queries containing "refund" get pulled to `return_or_refund` even when they're billing issues:
- "How long does a refund take if I paid by UPI?" -> `return_or_refund` (should be `billing_or_payment`)
- "I've been charged twice and need a refund" -> `return_or_refund` (should be `billing_or_payment`)

**Pattern 2: `general` is too vague**
The classifier rarely assigns `general` to anything. Instead, it maps:
- Wallet questions -> `membership`
- Account questions -> `membership`
- Trade-in/bulk order -> `product_info`

**Pattern 3: Shipping policy != order tracking**
The classifier distinguishes "where is my order?" from "how does shipping work?" but maps the latter to `general` instead of `order_status`.

**Implication for Week 2:** The query classifier needs better boundary definitions, especially for `general`, `billing_or_payment`, and `order_status`.

---

## 8. Diagrams

All diagrams are Excalidraw files (`.excalidraw`) located in the `diagrams/` directory. Open them at [excalidraw.com](https://excalidraw.com) (File > Open) or directly in VS Code with the Excalidraw extension.

### Diagram 1: Naive Support Pipeline Architecture
**File:** `diagrams/01_naive_pipeline_architecture.excalidraw`
Shows the end-to-end flow: Customer Query -> classify_intent (gpt-4o-mini) -> retrieve_policy (pgvector cosine search) -> generate_response (gpt-4o-mini) -> Structured Output. Includes the LangFuse observability layer and the "NO ESCALATION" gap callout.

### Diagram 2: 4-Dimensional Eval Harness
**File:** `diagrams/02_eval_harness_4_dimensions.excalidraw`
Shows how golden dataset entries flow through handle_query() and then fan out to all 4 evaluation dimensions with their respective scores: Classification (74%), Faithfulness (4.8/5), Correctness (4.1/5), and Routing (100% handle / 0% escalation).

### Diagram 3: Classification Confusion Matrix
**File:** `diagrams/03_classification_confusion.excalidraw`
Shows the stratified breakdown with color-coded accuracy tiers (green=100%, orange=partial, red=worst). Maps out all 3 confusion patterns: "refund" keyword bias, shipping != order tracking, and the "general" black hole.

### Diagram 4: Setup & Data Flow
**File:** `diagrams/04_setup_data_flow.excalidraw`
Shows all 3 project phases: Setup (corpus -> chunk -> embed -> pgvector), Runtime (query -> classify -> retrieve -> generate -> answer), and Eval (golden dataset -> eval harness -> 4-dimensional scorecard). Includes the data flow connection between runtime output and eval input.

---

## 9. Key Findings & Week 4 Baselines

### Baseline Metrics to Track

| Metric | Week 1 Baseline | Target (Week 4) |
|--------|-----------------|------------------|
| Classification Accuracy | 74% | 90%+ |
| Faithfulness | 4.8/5 | Maintain 4.5+/5 |
| Correctness | 4.1/5 | 4.5+/5 |
| Correct-handle routing | 100% | Maintain 100% |
| Missed-escalation caught | **0%** | **80%+** |
| Worst intent accuracy (`general`) | 20% | 70%+ |

### Critical Gaps Identified

1. **No escalation capability** (0% on should-escalate queries)
   - Week 4 must add confidence scoring + escalation thresholds

2. **`general` intent is a black hole** (20% accuracy)
   - Week 2 must refine intent boundaries or add sub-categories

3. **"refund" keyword bias** in classifier
   - "Refund" in query -> always `return_or_refund`, even for billing

4. **No customer context awareness**
   - Pipeline doesn't check customer tier (Gold/Silver/Standard)
   - Can't personalize return windows (30/45/60 days)

5. **Confidential data risk**
   - Corpus includes `11_internal_pricing.md` (cost margins, discount authority)
   - Retrieval may surface these chunks
   - Week 4 guardrails must filter confidential content

### What Worked Well

1. **RAG retrieval is solid** - 4.8/5 faithfulness shows pgvector + cosine similarity effectively surfaces relevant corpus chunks
2. **Clear intents are classified perfectly** - `return_or_refund`, `product_info`, `membership` all at 100%
3. **Observability is baked in** - All functions traced via LangFuse `@observe()` decorators
4. **Eval harness is system-agnostic** - Same judges work regardless of underlying system

---

## 10. What Comes Next

### Week 2: Retrieve Layer
- Query classifier for tool selection (not just intent classification)
- Proto-reasoning layer that decides **which tools to call**
- Better intent boundaries (fix the `general` black hole)

### Week 3: Optimize & Observe
- Full **LangGraph agent** with tool use
- Tools: Policy KB, Customer Lookup, Order Tracker, Human Escalation, Response Generator
- Model routing (different models for different tasks)
- Agent decision tracing

### Week 4: Harden & Deploy
- **Output guardrails** (filter confidential data like internal pricing)
- **Loop detection** (prevent circular agent reasoning)
- **Confidence-based escalation** (fix the 0% missed-escalation baseline)
- **AWS ECS Fargate deployment**

---

## Appendix: Files Modified/Created in Session 1

| File | Action | Description |
|------|--------|-------------|
| `scripts/eval_harness.py` | Modified | Implemented all 4 eval functions + `run_eval()` + `run_stratified_eval()` |
| `scripts/golden_dataset.json` | Created | 35 golden entries across 6 intents, 3 difficulties, 10 escalation cases |
| `.env` | Created | Configured with OpenAI + LangFuse API keys |
| `venv/` | Created | Python 3.13 virtual environment (resolves langfuse + Python 3.14 incompatibility) |

---

*Document generated: April 1, 2026*
*Project B - AI Systems in Production, Cohort 3*
