from models.abuse_detector import AbuseDetector

def test_abuse_detection_basic():
    d = AbuseDetector(retrain_if_missing=True, use_hf=False)
    out = d.predict("You are stupid")
    assert out["label"] is True
    assert out["score"] >= 0.5
