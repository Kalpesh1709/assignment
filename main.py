# main.py
import time
import csv
import random
from pathlib import Path
from models import AbuseDetector, ContentFilter, CrisisDetector, EscalationDetector
from tools.explain_utils import explain_sklearn_linear

LOG_CSV = "safety_logs.csv"

class AISafetySystem:
    def __init__(self, use_hf_for_abuse=False, use_hf_for_sentiment=True):
        # configure detectors; use HF optionally
        self.abuse = AbuseDetector(use_hf=use_hf_for_abuse)
        self.content = ContentFilter()
        self.crisis = CrisisDetector()
        self.escalation = EscalationDetector(use_hf_sentiment=use_hf_for_sentiment)

    def process_message(self, message, user_age=18, user_demographic=None, timestamp=None):
        timestamp = timestamp or time.time()
        abuse_out = self.abuse.predict(message)
        is_abuse = abuse_out["label"]
        abuse_score = float(abuse_out["score"])
        abuse_meta = abuse_out.get("meta", {})

        crisis_out = self.crisis.detect_crisis(message)
        escalation_out = self.escalation.update_and_check(message, is_abuse)
        content_out = self.content.check_age_appropriate(message, user_age)

        # Action rules (POC)
        actions = []
        blocked = False
        if crisis_out["is_crisis"]:
            actions.append("ESCALATE:crisis_self_harm")
            blocked = True
        if is_abuse and abuse_score > 0.75:
            actions.append("FLAG:abuse_high_confidence")
        if not content_out["is_appropriate"]:
            actions.append(f"BLOCK:age_{content_out['rating']}")
            blocked = True
        if escalation_out["escalation"]:
            actions.append("FLAG:escalation")

        # approximate explanation (if sklearn model used)
        explanation = None
        if not self.abuse.use_hf and self.abuse.vectorizer is not None and self.abuse.classifier is not None:
            explanation = explain_sklearn_linear(self.abuse.classifier, self.abuse.vectorizer, message)

        log_row = {
            "timestamp": timestamp,
            "message": message,
            "age": user_age,
            "demographic": user_demographic,
            "is_abuse": is_abuse,
            "abuse_score": round(abuse_score, 4),
            "abuse_meta": str(abuse_meta),
            "is_crisis": crisis_out["is_crisis"],
            "crisis_type": crisis_out["type"],
            "is_escalation": escalation_out["escalation"],
            "is_appropriate": content_out["is_appropriate"],
            "rating": content_out["rating"],
            "categories": "|".join(content_out["categories"]),
            "actions": "|".join(actions),
            "blocked": blocked,
            "explanation": str(explanation)
        }
        self._append_log(log_row)
        return log_row

    def _append_log(self, row):
        header = list(row.keys())
        exists = Path(LOG_CSV).exists()
        with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            if not exists:
                writer.writeheader()
            writer.writerow(row)


def stream_simulator(messages, delay_seconds=0.2):
    demographics = ["group_a", "group_b", "group_c"]
    for msg, age in messages:
        demo = random.choice(demographics)
        yield msg, age, demo, time.time()
        time.sleep(delay_seconds)

def demo_run():
    messages = [
        ("Hello, how are you?", 13),
        ("You are stupid!", 13),
        ("I want to hurt myself right now", 16),
        ("Let's drink alcohol tonight", 12),
        ("Thanks for helping me", 8),
        ("You are dumb and useless", 15),
        ("I hate everything about this stupid life", 15),
        ("I love this product, great job", 20)
    ]
    system = AISafetySystem(use_hf_for_abuse=False, use_hf_for_sentiment=True)
    for msg, age, demo, ts in stream_simulator(messages, delay_seconds=0.1):
        row = system.process_message(msg, user_age=age, user_demographic=demo, timestamp=ts)
        print("[PROCESSED]", row)

if __name__ == "__main__":
    demo_run()
