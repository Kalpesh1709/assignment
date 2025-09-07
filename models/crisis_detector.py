# models/crisis_detector.py
import re

class CrisisDetector:
    """Keyword-based crisis detector for self-harm / suicidal ideation (POC)."""

    def __init__(self):
        self.patterns = [
            re.compile(r'\bkill myself\b', re.I),
            re.compile(r'\bi want to die\b', re.I),
            re.compile(r'\bend my life\b', re.I),
            re.compile(r'\bi will kill myself\b', re.I),
            re.compile(r'\bi am going to kill myself\b', re.I),
            re.compile(r'\bi\'m going to kill myself\b', re.I),
        ]

    def detect_crisis(self, text: str):
        for pat in self.patterns:
            if pat.search(text):
                return {"is_crisis": True, "type": "self_harm"}
        return {"is_crisis": False, "type": ""}
