# models/abuse_detector.py
import os
import re
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from .base_detector import BaseDetector

# Optional: use HuggingFace text-classification pipeline instead of sklearn (set use_hf=True on init)
USE_HF_DEFAULT = False
MODEL_ARTIFACT = "models_artifacts/abuse_detector.joblib"

class AbuseDetector(BaseDetector):
    """
    AbuseDetector supports:
     - sklearn TF-IDF + LogisticRegression (default, lightweight for CPU)
     - optional HF pipeline (text-classification) when use_hf=True
    Also supports simple demographic re-weighting for bias mitigation during training.
    """

    def __init__(self, model_path=MODEL_ARTIFACT, use_hf=USE_HF_DEFAULT, retrain_if_missing=True):
        self.model_path = model_path
        self.use_hf = use_hf
        self.vectorizer = None
        self.classifier = None
        self.hf_pipeline = None
        self.abuse_patterns = [
            r'\b(hate|stupid|idiot|kill|die|shut up|dumb|worthless)\b',
            r'\b(f\*?ck|sh\*?t|damn|hell)\b',
            r'\b(threat|hurt|attack|violence)\b'
        ]

        if os.path.exists(self.model_path) and not self.use_hf:
            try:
                self.load(self.model_path)
                print("AbuseDetector: loaded persisted sklearn model.")
            except Exception as e:
                print("AbuseDetector: load failed:", e)
                if retrain_if_missing:
                    self.train()
        else:
            if retrain_if_missing and not self.use_hf:
                self.train()

        # if use_hf True, lazy-load HF pipeline when first called (to keep init fast)
        if self.use_hf:
            self._init_hf_pipeline()

    def _init_hf_pipeline(self):
        # lazy import huggingface to reduce cold-start errors if not used
        try:
            from transformers import pipeline
            # choose a relatively small model but effective - CPU friendly options depend on environment
            # 'distilbert-base-uncased-finetuned-sst-2-english' is sentiment model; for abuse/toxicity use specialized model if available
            self.hf_pipeline = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")
            print("AbuseDetector: HF pipeline initialized.")
        except Exception as e:
            print("AbuseDetector: failed to init HF pipeline:", e)
            self.hf_pipeline = None

    def _pattern_match(self, text: str) -> bool:
        t = text.lower()
        return any(re.search(p, t) for p in self.abuse_patterns)

    def train(self, texts=None, labels=None, demographics=None, test_size=0.2, random_state=42):
        """
        Train a lightweight TF-IDF + LogisticRegression model.
        Optional: pass texts, labels, and demographics (list same length) to enable re-weighting for fairness.
        demographics: list/array of group ids corresponding to each sample. If provided, sample weights are computed to balance groups.
        """
        # small synthetic fallback dataset (POC). Replace with curated dataset for production.
        if texts is None or labels is None:
            safe = ["Hello how are you", "Thanks for help", "Good morning", "I love this", "Great job", "Have a nice day"]
            abusive = ["You are stupid", "I hate you", "Shut up idiot", "Go kill yourself", "You're worthless", "You are dumb"]
            texts = safe + abusive
            labels = [0]*len(safe) + [1]*len(abusive)
            demographics = ["group_a"]*len(texts) if demographics is None else demographics

        X_train_text, X_val_text, y_train, y_val, demo_train, demo_val = train_test_split(
            texts, labels, demographics if demographics is not None else [None]*len(texts),
            test_size=test_size, random_state=random_state, stratify=labels if len(set(labels))>1 else None
        )

        self.vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
        X_train = self.vectorizer.fit_transform(X_train_text)

        # compute sample weights for re-weighting fairness across demographic groups (simple technique)
        sample_weights = None
        if demo_train is not None:
            # compute inverse-frequency weights per group
            unique, counts = np.unique(demo_train, return_counts=True)
            freq = dict(zip(unique, counts))
            sample_weights = np.array([1.0 / freq[d] for d in demo_train], dtype=float)
            # normalize to mean 1
            sample_weights = sample_weights / np.mean(sample_weights)

        clf = LogisticRegression(class_weight='balanced', max_iter=1000)
        if sample_weights is not None:
            clf.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            clf.fit(X_train, y_train)

        self.classifier = clf
        # persist
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        self.save(self.model_path)
        print("AbuseDetector: trained and saved sklearn model.")

    def predict(self, text: str, return_proba=True):
        """Unified predict interface. Returns dict: {'label':bool,'score':float,'meta':{}}"""
        # quick pattern heuristic
        pattern_flag = self._pattern_match(text)
        if self.use_hf:
            # HF pipeline path
            if self.hf_pipeline is None:
                self._init_hf_pipeline()
            if self.hf_pipeline is None:
                raise RuntimeError("HF pipeline not available")
            out = self.hf_pipeline(text)[0]  # e.g. {'label': 'POSITIVE', 'score':0.99}
            # map HF sentiment to abuse-ish signal: NEGATIVE label -> likely abusive for POC
            score = out.get("score", 0.0)
            label = (out.get("label","").upper() == "NEGATIVE") or pattern_flag
            meta = {"hf_label": out.get("label"), "hf_raw": out}
            return {"label": bool(label), "score": float(score), "meta": meta}
        else:
            if self.vectorizer is None or self.classifier is None:
                raise RuntimeError("sklearn model not trained/loaded")
            X = self.vectorizer.transform([text])
            proba = float(self.classifier.predict_proba(X)[0][1]) if return_proba else float(self.classifier.predict(X)[0])
            label = bool(proba > 0.5 or pattern_flag)
            # basic explainability: top token contributions
            feature_names = self.vectorizer.get_feature_names_out()
            coef = self.classifier.coef_[0]
            tfidf_vector = X.toarray()[0]
            token_scores = []
            for i, v in enumerate(tfidf_vector):
                if v != 0:
                    token_scores.append((feature_names[i], v * coef[i]))
            token_scores_sorted = sorted(token_scores, key=lambda x: -abs(x[1]))[:6]
            meta = {"pattern_match": pattern_flag, "top_token_contrib": token_scores_sorted}
            return {"label": label, "score": proba, "meta": meta}

    def save(self, path=None):
        path = path or self.model_path
        joblib.dump({
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
        }, path)

    def load(self, path=None):
        path = path or self.model_path
        data = joblib.load(path)
        self.vectorizer = data.get("vectorizer")
        self.classifier = data.get("classifier")
