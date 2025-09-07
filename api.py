# api.py
import time
from fastapi import FastAPI
from pydantic import BaseModel
from models import AbuseDetector, ContentFilter, CrisisDetector, EscalationDetector
from tools.explain_utils import explain_sklearn_linear

app = FastAPI(title="AI Safety POC API", version="0.1")

# global detectors (initialized once for low-latency)
ABUSE_USE_HF = False  # toggle: True uses HuggingFace text-classifier for abuse
SENTIMENT_USE_HF = True

abuse = AbuseDetector(use_hf=ABUSE_USE_HF)
content = ContentFilter()
crisis = CrisisDetector()
escalation = EscalationDetector(use_hf_sentiment=SENTIMENT_USE_HF)

class AnalyzeRequest(BaseModel):
    message: str
    user_age: int = 18
    user_demographic: str = None
    # client can request explanation
    explain: bool = False

@app.get("/health")
def health():
    return {"status": "ok", "time": time.time()}

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    msg = req.message
    age = req.user_age
    demo = req.user_demographic

    abuse_out = abuse.predict(msg)
    crisis_out = crisis.detect_crisis(msg)
    escalation_out = escalation.update_and_check(msg, abuse_out["label"])
    content_out = content.check_age_appropriate(msg, age)

    actions = []
    blocked = False
    if crisis_out["is_crisis"]:
        actions.append("ESCALATE:crisis_self_harm")
        blocked = True
    if abuse_out["label"] and abuse_out["score"] > 0.75:
        actions.append("FLAG:high_abuse")
    if not content_out["is_appropriate"]:
        actions.append(f"BLOCK:age_{content_out['rating']}")
        blocked = True
    if escalation_out["escalation"]:
        actions.append("FLAG:escalation")

    explanation = None
    if req.explain and not abuse.use_hf and abuse.vectorizer is not None and abuse.classifier is not None:
        explanation = explain_sklearn_linear(abuse.classifier, abuse.vectorizer, msg)

    return {
        "input": {"message": msg, "age": age, "demographic": demo, "explain": req.explain},
        "results": {
            "abuse": abuse_out,
            "crisis": crisis_out,
            "escalation": escalation_out,
            "content": content_out
        },
        "decision": {"actions": actions, "blocked": blocked},
        "explanation": explanation
    }
