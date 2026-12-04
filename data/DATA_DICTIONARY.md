# Data Dictionary (Bitext Customer Support, English)

| Column | Description |
|---|---|
| text | Original complaint text (trimmed) |
| text_clean | Lowercased, punctuation removed, placeholders turned into ph_* tokens. Use for TF-IDF |
| category | Target label, 11 classes: ACCOUNT, ORDER, REFUND, INVOICE, CONTACT, PAYMENT, FEEDBACK, DELIVERY, SHIPPING, SUBSCRIPTION, CANCEL |
| intent | Finer label (27 classes), optional |
| flags | Bitext linguistic tags (typos, colloquial, politeness), for analysis only |
| has_placeholder | True if the original text had a {{...}} placeholder |
| response | (clean_full.csv only) Bitext template reply, templated, not a real knowledge base |
