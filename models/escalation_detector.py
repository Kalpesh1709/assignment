from collections import deque
try:
    from transformers import pipeline
except Exception:
    pipeline = None

class EscalationDetector:
    """
    Track rolling sentiment and detect escalation. Uses HF sentiment pipeline if available,
    otherwise uses simple rule-based polarity.
    """

    def __init__(self, window_size=5, neg_threshold=-0.3, use_hf_sentiment=True):
        self.history = deque(maxlen=window_size)
        self.neg_threshold = neg_threshold
        self.use_hf_sentiment = use_hf_sentiment
        self.sentiment_pipeline = None
        if self.use_hf_sentiment:
            self._init_pipeline()

    def _init_pipeline(self):
        if pipeline is None:
            self.sentiment_pipeline = None
            return
        try:
            # Use a small sentiment model - can be replaced with a more robust one
            self.sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
        except Exception as e:
            print("EscalationDetector: failed to init HF sentiment pipeline:", e)
            self.sentiment_pipeline = None

    def _sentiment_score(self, text: str):
        if self.use_hf_sentiment and self.sentiment_pipeline is None:
            self._init_pipeline()
        if self.sentiment_pipeline:
            out = self.sentiment_pipeline(text)[0]
            score = out.get("score", 0.0)
            # map POSITIVE -> positive, NEGATIVE -> negative
            return -score if out.get("label","").upper()=="NEGATIVE" else score
        # fallback simple heuristic:
        neg_words = ['hate','stupid','idiot','kill','die','sad','angry','dumb','worthless']
        pos_words = ['thanks','love','great','good','happy','nice']
        neg = sum(1 for w in neg_words if w in text.lower())
        pos = sum(1 for w in pos_words if w in text.lower())
        if pos+neg == 0:
            return 0.0
        return (pos - neg) / (pos + neg)

    def update_and_check(self, text: str, abuse_detected: bool=False):
        s = self._sentiment_score(text)
        self.history.append(s)
        if len(self.history) >= 3:
            negatives = sum(1 for v in self.history if v < self.neg_threshold)
            if negatives >= 2:
                if abuse_detected or all(v < 0 for v in list(self.history)[-3:]):
                    return {"escalation": True, "recent_scores": list(self.history)}
        return {"escalation": False, "recent_scores": list(self.history)}
