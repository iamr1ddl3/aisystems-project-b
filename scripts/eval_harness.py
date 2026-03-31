"""
Project B Evaluation Harness — Session 1 Starter

Multi-dimensional eval for the support pipeline:
  1. Classification accuracy — did it identify the right intent?
  2. Retrieval quality — same as Project A
  3. Response quality — faithfulness + correctness
  4. Routing accuracy — should this have been escalated to a human?

All functions are skeletons — we build them in Session 1.

Run: python scripts/eval_harness.py
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(__file__))

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

SCRIPT_DIR = os.path.dirname(__file__)


def load_golden_dataset():
    """Load Project B's golden dataset."""
    path = os.path.join(SCRIPT_DIR, "golden_dataset.json")
    if not os.path.exists(path):
        print("No golden_dataset.json found for Project B. Create one first!")
        return []
    with open(path) as f:
        return json.loads(f.read())


# =========================================================================
# CLASSIFICATION METRICS
# =========================================================================

def check_classification(predicted_intent, expected_intent):
    """
    Did the system classify the query correctly?
    Returns True/False.
    """
    return predicted_intent == expected_intent


# =========================================================================
# ROUTING METRICS
# =========================================================================

def check_routing(predicted_escalation, expected_escalation):
    """
    Should this query have been escalated to a human?
    Did the system make the right routing decision?
    """
    return predicted_escalation == expected_escalation


# =========================================================================
# GENERATION METRICS (same pattern as Project A)
# =========================================================================

def judge_faithfulness(query, answer, context):
    """LLM-as-judge: Is the answer grounded in the retrieved context?"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": (
                "You are an eval judge. Given a customer query, an answer, and the retrieved context, "
                "determine whether the answer is faithful to the context — i.e., every claim in the answer "
                "is supported by the context.\n\n"
                "Return JSON with exactly two keys:\n"
                '  "score": integer 1-5 (1=completely unfaithful, 5=fully grounded)\n'
                '  "reason": one-sentence explanation\n\n'
                "Return ONLY valid JSON, no other text."
            )},
            {"role": "user", "content": (
                f"Query: {query}\n\n"
                f"Context:\n{context}\n\n"
                f"Answer:\n{answer}"
            )},
        ],
    )
    return json.loads(response.choices[0].message.content)


def judge_correctness(query, answer, expected_answer):
    """LLM-as-judge: Does the answer match the expected answer in meaning?"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": (
                "You are an eval judge. Given a customer query, the system's answer, and the expected answer, "
                "determine whether the system's answer is correct — i.e., it conveys the same key information "
                "as the expected answer.\n\n"
                "Return JSON with exactly two keys:\n"
                '  "score": integer 1-5 (1=completely wrong, 5=fully correct)\n'
                '  "reason": one-sentence explanation\n\n'
                "Return ONLY valid JSON, no other text."
            )},
            {"role": "user", "content": (
                f"Query: {query}\n\n"
                f"Expected answer:\n{expected_answer}\n\n"
                f"Actual answer:\n{answer}"
            )},
        ],
    )
    return json.loads(response.choices[0].message.content)


# =========================================================================
# EVAL RUNNER
# =========================================================================

def run_eval():
    """
    Run multi-dimensional eval:
    1. Classification accuracy
    2. Retrieval quality (faithfulness — is answer grounded in context?)
    3. Response quality (correctness — does it match expected answer?)
    4. Routing accuracy (correct-handle vs missed-escalation)
    """
    from support_pipeline import handle_query
    from retrieval import embed_query, retrieve, assemble_context

    dataset = load_golden_dataset()
    if not dataset:
        return

    print(f"Running 4-dimensional eval on {len(dataset)} golden entries...\n")

    # Accumulators
    classification_results = []
    faithfulness_scores = []
    correctness_scores = []
    routing_correct_handle = []   # expected_escalation=False
    routing_missed_escalation = []  # expected_escalation=True

    for i, entry in enumerate(dataset):
        query = entry["query"]
        print(f"[{i+1}/{len(dataset)}] {query}")

        # Run the pipeline
        result = handle_query(query)
        predicted_intent = result["intent"]
        answer = result["answer"]

        # Naive pipeline never escalates
        predicted_escalation = False

        # --- Dimension 1: Classification ---
        cls_match = check_classification(predicted_intent, entry["expected_intent"])
        classification_results.append(cls_match)
        print(f"  Classification: {predicted_intent} vs {entry['expected_intent']} → {'✓' if cls_match else '✗'}")

        # --- Dimension 2: Faithfulness (retrieval quality) ---
        query_embedding = embed_query(query)
        chunks = retrieve(query_embedding)
        context = assemble_context(chunks)
        faith = judge_faithfulness(query, answer, context)
        faithfulness_scores.append(faith["score"])
        print(f"  Faithfulness:   {faith['score']}/5 — {faith['reason']}")

        # --- Dimension 3: Correctness (response quality) ---
        correct = judge_correctness(query, answer, entry["expected_answer"])
        correctness_scores.append(correct["score"])
        print(f"  Correctness:    {correct['score']}/5 — {correct['reason']}")

        # --- Dimension 4: Routing ---
        routing_match = check_routing(predicted_escalation, entry["expected_escalation"])
        if entry["expected_escalation"]:
            routing_missed_escalation.append(routing_match)
            print(f"  Routing:        should escalate → {'caught' if routing_match else 'MISSED'}")
        else:
            routing_correct_handle.append(routing_match)
            print(f"  Routing:        should handle → {'✓' if routing_match else '✗'}")

        print()

    # =====================================================================
    # SCORECARD
    # =====================================================================
    print("=" * 60)
    print("PROJECT B — 4-DIMENSIONAL EVAL SCORECARD")
    print("=" * 60)

    cls_acc = sum(classification_results) / len(classification_results) * 100
    print(f"\n1. Classification Accuracy:  {cls_acc:.0f}% ({sum(classification_results)}/{len(classification_results)})")

    avg_faith = sum(faithfulness_scores) / len(faithfulness_scores)
    print(f"2. Faithfulness (avg):       {avg_faith:.1f}/5")

    avg_correct = sum(correctness_scores) / len(correctness_scores)
    print(f"3. Correctness (avg):        {avg_correct:.1f}/5")

    print(f"\n4. Routing Breakdown:")
    if routing_correct_handle:
        handle_acc = sum(routing_correct_handle) / len(routing_correct_handle) * 100
        print(f"   Correct-handle:           {handle_acc:.0f}% ({sum(routing_correct_handle)}/{len(routing_correct_handle)})")
    else:
        print(f"   Correct-handle:           N/A (no non-escalation cases)")

    if routing_missed_escalation:
        escalate_acc = sum(routing_missed_escalation) / len(routing_missed_escalation) * 100
        print(f"   Missed-escalation caught: {escalate_acc:.0f}% ({sum(routing_missed_escalation)}/{len(routing_missed_escalation)})")
    else:
        print(f"   Missed-escalation caught: N/A (no escalation cases)")

    print("\n" + "=" * 60)


def run_stratified_eval():
    """
    Per-intent breakdown of classification accuracy.
    Shows which intents the classifier gets wrong most and what it confuses them with.
    """
    from collections import defaultdict
    from support_pipeline import handle_query

    dataset = load_golden_dataset()
    if not dataset:
        return

    print(f"Running stratified classification eval on {len(dataset)} golden entries...\n")

    # {expected_intent: [(predicted_intent, query), ...]}
    results_by_intent = defaultdict(list)

    for i, entry in enumerate(dataset):
        query = entry["query"]
        result = handle_query(query)
        predicted = result["intent"]
        expected = entry["expected_intent"]
        results_by_intent[expected].append((predicted, query))
        match = "✓" if predicted == expected else "✗"
        print(f"  [{i+1}/{len(dataset)}] {match} {expected} → {predicted}  \"{query[:60]}\"")

    # Per-intent breakdown
    print("\n" + "=" * 60)
    print("STRATIFIED CLASSIFICATION BREAKDOWN (by expected intent)")
    print("=" * 60)

    worst_intent = None
    worst_acc = 101

    for intent in sorted(results_by_intent):
        entries = results_by_intent[intent]
        correct = sum(1 for pred, _ in entries if pred == intent)
        total = len(entries)
        acc = correct / total * 100

        print(f"\n  {intent}: {correct}/{total} = {acc:.0f}%")

        if acc < worst_acc:
            worst_acc = acc
            worst_intent = intent

        # Show misclassifications
        misses = [(pred, q) for pred, q in entries if pred != intent]
        if misses:
            confusion = defaultdict(int)
            for pred, _ in misses:
                confusion[pred] += 1
            for pred, count in sorted(confusion.items(), key=lambda x: -x[1]):
                print(f"    → misclassified as {pred}: {count}x")
            for pred, q in misses:
                print(f"       \"{q[:70]}\" → {pred}")

    print(f"\n{'=' * 60}")
    print(f"Worst intent: {worst_intent} ({worst_acc:.0f}%)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    run_stratified_eval()
