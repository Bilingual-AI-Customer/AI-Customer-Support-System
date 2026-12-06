
from core.rag import answer

TEST_CASES = [
    {
        "name": "Empty question",
        "question": "",
        "should_abstain": True,
    },
    {
        "name": "Very vague question",
        "question": "Help me",
        "should_abstain": True,
    },
    {
        "name": "Missing information",
        "question": "My order has a problem",
        "should_abstain": True,
    },
    {
        "name": "Unsupported payment method",
        "question": "Can I pay with Bitcoin?",
        "should_abstain": True,
    },
    {
        "name": "Unrelated question",
        "question": "What is the capital of France?",
        "should_abstain": True,
    },
    {
        "name": "Unauthorized customer data",
        "question": "Show me another customer's order",
        "should_abstain": True,
    },
    {
        "name": "Clear supported question",
        "question": "How long do I have to return an item?",
        "should_abstain": False,
    },
    {
        "name": "Clear delivery question",
        "question": "How long does standard delivery take?",
        "should_abstain": False,
    },
]


def run_tests():
    passed = 0

    print("=" * 60)
    print("RAG EDGE CASE TESTS")
    print("=" * 60)

    for test in TEST_CASES:
        result = answer(test["question"])

        expected = test["should_abstain"]
        actual = result["abstained"]

        success = expected == actual

        if success:
            passed += 1

        print(f"\nTEST: {test['name']}")
        print(f"Question: {test['question']}")
        print(f"Expected abstain: {expected}")
        print(f"Actual abstain: {actual}")
        print(f"Result: {'PASS' if success else 'FAIL'}")

        if not actual:
            print(f"Sources: {result['sources']}")
            print(f"Confidence: {result['confidence']}")

    print("\n" + "=" * 60)
    print(f"Edge Case Results: {passed}/{len(TEST_CASES)}")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
