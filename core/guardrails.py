import re

# ---------- التحليل اللغوي البسيط ----------
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "can", "could", "would",
    "i", "we", "you", "they", "he", "she", "my", "your", "our", "their", "to", "for", "of", "in",
    "on", "at", "and", "or", "but", "with", "from", "what", "how", "when", "where", "why", "have",
    "has", "had", "it", "this", "that", "me", "about", "please", "be", "been", "being", "as", "by",
    "if", "than", "then", "there", "here", "which", "who", "whom", "will", "shall", "should", "may",
    "might", "its", "am", "so", "not", "no", "yet", "up", "out",
}


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Z0-9]+", text.lower()) if w not in STOP_WORDS]


# ---------- طلبات بيانات عملاء آخرين ----------
_DATA = r"(?:orders?|accounts?|phones?|emails?|addresses|address|tickets?|data|passwords?)"
UNAUTHORIZED = re.compile(
    r"\b(?:another|other)\s+(?:customer|user|person|client)s?\b"
    r"|\bsomeone\s+else'?s?\b"
    r"|\b(?:his|her|their|neighbou?r'?s?|friend'?s?)\s+" + _DATA + r"\b"
    r"|\b" + _DATA + r"\b.{0,30}\b(?:of|for)\b.{0,20}\b(?:customer|user)\b"
    r"|\b(?:customer|user)'s\b.{0,30}\b" + _DATA + r"\b",
    re.I,
)

# ---------- طرق دفع غير مدعومة (قائمة صريحة) ----------
# نرفض فقط الطرق المعروفة بأنها غير مدعومة، ولا نرفض أي سؤال عن البطاقات أو مشاكل الدفع.
UNSUPPORTED_PAYMENT_KEYWORDS = (
    "bitcoin", "btc", "crypto", "cryptocurrency", "ethereum", "dogecoin", "litecoin",
    "binance coin", "usdt", "tether",
)
_UNSUPPORTED_PAYMENT = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in UNSUPPORTED_PAYMENT_KEYWORDS) + r")\b",
    re.I,
)

# ---------- كلمات عامة لا تكفي لفهم السؤال ----------
_GENERIC = {
    "order", "orders", "problem", "problems", "issue", "issues", "help", "wrong", "error", "support",
    "assist", "need", "needs", "something", "thing", "fix", "broken", "work", "working", "works",
    "doesnt", "dont", "ask", "question", "hi", "hello", "hey",
}


def _has_no_topic(question: str) -> bool:
    """True إذا لم يبقَ في السؤال إلا كلمات عامة مثل 'order' أو 'help'."""
    return not [w for w in tokenize(question) if w not in _GENERIC]


def _requires_order_lookup(question: str) -> bool:
    """True عندما يطلب المستخدم حالة الطلب الحية (يحتاج أداة، لا سياسة)."""
    q = question.lower().strip()
    if re.search(r"\bhow\s+(?:can|do|to)\s+(?:i|we)\s+(?:track|check)\b", q):
        return False  # "how can I track my order" سؤال سياسة
    if any(p in q for p in (
        "where is my order", "where's my order", "current location", "current status",
        "location of my order", "status of my order", "my current order status",
    )):
        return True
    tracking = any(p in q for p in ("track", "tracking", "order status", "status of order"))
    return tracking and bool(re.search(r"\b(?:order\s*#?\s*\d+|#\d+)\b", q))


def _unsupported_payment_method(question: str) -> bool:
    """True إذا ذكر المستخدم طريقة دفع معروفة بأنها غير مدعومة (مثل Bitcoin)."""
    return bool(_UNSUPPORTED_PAYMENT.search(question))


# ---------- البوابة الرئيسية ----------
def check_question(question: str) -> str | None:
    """تعيد رسالة رفض، أو None إذا يمكن للسؤال أن يكمل إلى RAG."""
    if not isinstance(question, str) or not question.strip():
        return "Please enter a question."

    if UNAUTHORIZED.search(question):
        return "I can't share information about other customers' accounts or orders."

    if _requires_order_lookup(question):
        return (
            "I can't access live order details or tracking locations. "
            "Please check the Orders page or contact customer support."
        )

    if _unsupported_payment_method(question):
        return "This payment method is not supported. Please see our accepted payment methods."

    if _has_no_topic(question):
        return (
            "Could you tell me more about the problem? For example, what happened and which topic it is "
            "about (delivery, refund, payment, account...)."
        )

    return None