import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import json
import re
import numpy as np

from core.config import BERT_MAX_LENGTH, BERT_MODEL_DIR, HF_MODEL_REPO, HF_TOKEN, TRIAGE_CONFIG_PATH

ARABIC_CHARS = re.compile(r"[\u0600-\u06FF]")

def resolve_model_source() -> str:
    if (BERT_MODEL_DIR / "model.safetensors").exists():
        return str(BERT_MODEL_DIR)
    return HF_MODEL_REPO

def clean_text(text: str) -> str:
    text = re.sub(r"\{\{\s*([^}]+?)\s*\}\}", lambda m: m.group(1).strip().lower(), str(text).strip())
    return re.sub(r"\s+", " ", text)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1)) / temperature
    logits = logits - logits.max(-1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(-1, keepdims=True)


class ComplaintClassifier:

    if HF_TOKEN:
        os.environ["HF_TOKEN"] = HF_TOKEN

    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        with open(TRIAGE_CONFIG_PATH, encoding="utf-8") as f:
            self.temperature = json.load(f)["T"]

        model_source = resolve_model_source()
        self.tokenizer = AutoTokenizer.from_pretrained(model_source, token=HF_TOKEN)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_source, token=HF_TOKEN).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def predict(self, text: str) -> dict:
        encoded = self.tokenizer(
            clean_text(text),
            truncation=True,
            max_length=BERT_MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)

        with self.torch.no_grad():
            logits = self.model(**encoded).logits[0].cpu().numpy()

        raw = np.exp(logits - logits.max())
        probs = apply_temperature(raw / raw.sum(), self.temperature)

        order = probs.argsort()[::-1]
        return {
            "category": self.labels[int(order[0])],
            "confidence": round(float(probs[order[0]]), 3),
            "top3": [(self.labels[i], round(float(probs[i]), 3)) for i in order[:3]],
            "probs": {label: round(float(p), 4) for label, p in zip(self.labels, probs)},
            "english_only_warning": bool(ARABIC_CHARS.search(str(text))),
        }