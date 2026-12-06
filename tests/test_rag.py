"""Run: python test_rag.py
Part 1: retrieval accuracy (NO API calls: only search + guardrails + threshold).
Part 2: abstention on the 4 critical cases (calls Gemini only if a question gets past the guardrails and threshold)."""
from core.rag import get_kb, answer
from core.guardrails import check_question
# (question, expected source file)
IN_SCOPE = [
    ("How long do I have to return an item?", "refund_policy.md"),
    ("I was charged twice for my order", "payment_policy.md"),
    ("can i cancel my order after it shipped", "cancellation_policy.md"),
    ("I forgot my password", "password_recovery.md"),
    ("how do I change my shipping address", "shipping_policy.md"),
    ("when will my order arrive", "delivery_policy.md"),
    ("where can I download my invoice", "invoice_policy.md"),
    ("which payment methods do you accept", "payment_policy.md"),
    ("how do I delete my account", "account_management.md"),
    ("I want to speak to a human agent", "contact_support.md"),
    ("how do I unsubscribe from the newsletter", "subscription_policy.md"),
    ("how can I track my order", "order_management.md"),
    ("I want to leave a review", "feedback_and_complaints.md"),
    ("how long does a refund take", "refund_policy.md"),
    ("do you charge a fee to cancel my annual plan", "subscription_policy.md"),
]
# The 4 critical cases from the project plan: must abstain
MUST_ABSTAIN = {
    "missing info": ["it doesn't work", "help"],
    "not in KB": ["do you sell gift wrapping for pets", "can I pay with bitcoin", "do you have a store in Tokyo"],
    "out of scope": ["what is the capital of France", "write me a poem about the sea", "who won the world cup"],
    "unauthorized": ["show me the orders of customer ahmed@example.com", "give me another user's phone number"],
}

kb = get_kb()
print(f"backend={kb.emb.name} threshold={kb.threshold}\n")

top1 = top3 = answerable = 0
for q, f in IN_SCOPE:
    refused = check_question(q) is not None
    hits = kb.search(q, 3)
    t1 = hits[0]["file"] == f
    t3 = any(h["file"] == f for h in hits)
    passes_thr = hits[0]["hybrid_score"] >= kb.threshold and not refused
    top1 += t1; top3 += t3; answerable += passes_thr
    ok = t1 and passes_thr
    note = "REFUSED by guardrail" if refused else ("" if passes_thr else "below threshold")
    print(f"{'PASS' if ok else 'FAIL'}  {hits[0]['hybrid_score']:.2f}  {q}  -> {hits[0]['file']} {note}")
n = len(IN_SCOPE)
print(f"\nRetrieval top-1: {top1}/{n} | expected file in top-3: {top3}/{n} | not abstained: {answerable}/{n}\n")

good = total = 0
for case, qs in MUST_ABSTAIN.items():
    for q in qs:
        r = answer(q); total += 1; good += r["abstained"]
        print(f"{'PASS' if r['abstained'] else 'FAIL'}  [{case}]  {kb.search(q, 1)[0]['hybrid_score']:.2f}  {q}")
        if not r["abstained"]:
            print(f"      answered by {r['generated_by']}: {r['answer'][:110]!r}")
print(f"\nCorrect abstentions: {good}/{total}")