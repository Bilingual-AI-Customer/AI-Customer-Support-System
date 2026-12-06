
from core.rag import answer

TEST_CASES = [
    {
        "question": "How long do I have to return an item?",
        "expected_source": "refund_policy.md",
        "expected_phrases": [
            "30 days",
            "unused",
            "original packaging"
        ],
    },
    {
        "question": "Can I cancel my order after it shipped?",
        "expected_source": "cancellation_policy.md",
        "expected_phrases": [
            "cannot be cancelled",
            "refuse delivery",
            "return the item"
        ],
    },
    {
        "question": "When will my order arrive?",
        "expected_source": "delivery_policy.md",
        "expected_phrases": [
            "3 to 5 business days",
            "1 to 2 business days",
            "7 to 14 business days"
        ],
    },
    {
        "question": "Can I pay with PayPal?",
        "expected_source": "payment_policy.md",
        "expected_phrases": [
            "PayPal",
            "Visa",
            "Mastercard"
        ],
    },
    {
        "question": "Can I pay with Bitcoin?",
        "expected_source": None,
        "expected_abstained": True,
        "expected_phrases": [
    "don't have enough information",
    "human agent"
],
    },
]


def run_tests():
    passed = 0
    total = len(TEST_CASES)

    for i, test in enumerate(TEST_CASES, 1):
        result = answer(test["question"])

        answer_text = result["answer"].lower()

        sources = result["sources"]
        source_files = [s["file"] for s in sources]

        expected_source = test.get("expected_source")
        expected_abstained = test.get("expected_abstained", False)

        # Check expected source
        source_ok = (
            expected_source is None
            or expected_source in source_files
        )

        # Check abstention behavior
        abstain_ok = (
            result["abstained"] == expected_abstained
        )

        # Check required answer content
        expected_phrases = test.get("expected_phrases", [])

        missing_phrases = [
            phrase
            for phrase in expected_phrases
            if phrase.lower() not in answer_text
        ]

        content_ok = len(missing_phrases) == 0

        status = source_ok and abstain_ok and content_ok

        if status:
            passed += 1

        print("\n" + "=" * 60)
        print(f"TEST {i}: {test['question']}")
        print("=" * 60)

        print("Answer:", result["answer"])
        print("Sources:", source_files)
        print("Confidence:", result["confidence"])
        print("Abstained:", result["abstained"])

        print(
            "Source check:",
            "PASS" if source_ok else "FAIL"
        )

        print(
            "Abstention check:",
            "PASS" if abstain_ok else "FAIL"
        )

        print(
            "Content check:",
            "PASS" if content_ok else "FAIL"
        )

        if missing_phrases:
            print("Missing phrases:", missing_phrases)

        print("Result:", "PASS" if status else "FAIL")

    print("\n" + "=" * 60)
    print(f"Answer Quality Tests: {passed}/{total}")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()

