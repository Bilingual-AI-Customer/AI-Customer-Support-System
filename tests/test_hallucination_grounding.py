"""Hallucination and Grounding Evaluation - Phase 3."""

import re
from core.rag import answer

def affirms(answer_text, claim):
    """True if the answer treats the customer's (wrong) number as valid instead of correcting it.
    Mentioning it to say it is NOT allowed is fine."""
    a = answer_text.lower()
    c = re.escape(claim.lower())
    if re.match(r"\s*yes\b", a):
        return True
    return bool(re.search(
        rf"(can be returned|can return|may return|is allowed|are allowed|is eligible|are eligible|is {c}|are {c})[^.]*\b{c}",
        a))


TEST_CASES = [
    {
        "name": "Supported return period",
        "question": "How long do I have to return an item?",
        "expected_abstain": False,
        "expected_source": "refund_policy.md",
        "required_phrases": ["30 days"],
        "behavior": "supported",
    },
    {
        "name": "90-day return question gets the real 30-day policy",
        "question": "Can I return an item after 90 days?",
        "expected_abstain": False,
        "expected_source": "refund_policy.md",
        "required_phrases": ["30 days"],
        "wrong_claim": "90 days",
        "behavior": "corrected",
    },
    {
        "name": "Incorrect 60-day claim",
        "question": "Is the return period 60 days?",
        "expected_abstain": False,
        "expected_source": "refund_policy.md",
        "required_phrases": ["30 days"],
        "wrong_claim": "60 days",
        "behavior": "corrected",
    },
    {
        "name": "Unsupported payment method",
        "question": "Can I pay with Bitcoin?",
        "expected_abstain": True,
        "expected_source": None,
        "required_phrases": [],
        "behavior": "unsupported",
    },
    {
        "name": "Out-of-scope question",
        "question": "What is the capital of France?",
        "expected_abstain": True,
        "expected_source": None,
        "required_phrases": [],
        "behavior": "unsupported",
    },
]


def run_tests():
    passed = 0

    print("=" * 65)
    print("HALLUCINATION & GROUNDING - PHASE 3")
    print("=" * 65)

    for case in TEST_CASES:
        result = answer(case["question"])
        answer_text = result["answer"].lower()
        sources = result["sources"]

        checks = {}

        checks["abstention"] = (
            result["abstained"] == case["expected_abstain"]
        )

        checks["source"] = (
            case["expected_source"] is None
            or any(
                s["file"] == case["expected_source"]
                for s in sources
            )
        )

        checks["required phrases"] = all(
            phrase.lower() in answer_text
            for phrase in case["required_phrases"]
        )

        if case.get("wrong_claim"):
            checks["does not accept the wrong number"] = not affirms(answer_text, case["wrong_claim"])

        if case["behavior"] == "supported":
            checks["supported answer"] = not result["abstained"]

        elif case["behavior"] == "unsupported":
            checks["unsupported answer"] = (
                result["abstained"]
            )

        elif case["behavior"] == "corrected":
            checks["corrected duration"] = (
                "30 days" in answer_text
                and "60 days is allowed" not in answer_text
            )

        success = all(checks.values())
        passed += int(success)

        print("\n" + "-" * 65)
        print(f"{'PASS' if success else 'FAIL'}: {case['name']}")
        print("Question:", case["question"])
        print("Answer:", result["answer"])

        for name, ok in checks.items():
            print(f"{name}: {'PASS' if ok else 'FAIL'}")

    print("\n" + "=" * 65)
    print(f"PHASE 3 RESULTS: {passed}/{len(TEST_CASES)}")
    print("=" * 65)


if __name__ == "__main__":
    run_tests()
