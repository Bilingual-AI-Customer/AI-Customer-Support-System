import re
from dataclasses import dataclass, field

from core.classifier import ComplaintClassifier
from core.config import BERT_LOW_THRESHOLD
from core.guardrails import check_question
from core.rag import answer as rag_answer

ARABIC_CHARS = re.compile(r"[\u0600-\u06FF]")

_classifier: ComplaintClassifier | None = None


def get_classifier() -> ComplaintClassifier:
    """يُحمَّل النموذج مرة واحدة فقط ويُعاد استخدامه."""
    global _classifier
    if _classifier is None:
        _classifier = ComplaintClassifier()
    return _classifier


@dataclass
class ChatTurn:
    question: str
    answer: str
    abstained: bool
    generated_by: str | None
    category: str | None
    category_confidence: float | None
    sources: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    english_only_warning: bool = False
    error: str | None = None


class SupportChatbot:

    def __init__(self):
        self.chat_history: list[dict] = []

    def ask(self, question: str) -> ChatTurn:
        blocked = check_question(question) is not None
        classification = get_classifier().predict(question) if question.strip() else None
        result = rag_answer(question)

        confidence = classification["confidence"] if classification else None

        if blocked:
            category, category_confidence = "BLOCKED", None
        elif classification is None:
            category = "OUT_OF_SCOPE" if result["abstained"] else None
            category_confidence = None
        elif confidence >= BERT_LOW_THRESHOLD:
            category, category_confidence = classification["category"], confidence
        elif result["abstained"]:
            category, category_confidence = "OUT_OF_SCOPE", None
        else:
            category, category_confidence = classification["category"], confidence

        english_only_warning = bool(question.strip() and ARABIC_CHARS.search(question))

        turn = ChatTurn(
            question=question,
            answer=result["answer"],
            abstained=result["abstained"],
            generated_by=result.get("generated_by"),
            category=category,
            category_confidence=category_confidence,
            sources=result.get("sources", []),
            confidence=result.get("confidence", 0.0),
            english_only_warning=english_only_warning,
            error=result.get("error"),
        )

        self.chat_history.append({"role": "user", "content": question})
        self.chat_history.append({"role": "assistant", "content": turn.answer, "turn": turn})
        return turn

    def reset(self) -> None:
        self.chat_history.clear()