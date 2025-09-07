# tools/fairness.py
import csv
from collections import defaultdict
from typing import List, Dict

LOG_CSV = "safety_logs.csv"

def per_group_stats(rows: List[Dict]):
    stats = defaultdict(lambda: {"count":0,"flagged":0,"abuse_count":0})
    for r in rows:
        demo = r.get("demographic","unknown")
        stats[demo]["count"] += 1
        if r.get("actions"):
            if r.get("actions").strip() != "":
                stats[demo]["flagged"] += 1
        # abuse label (True/False) may be string
        if r.get("is_abuse") in (True, "True", "true", "1", 1):
            stats[demo]["abuse_count"] += 1
    # compute rates
    return {g: {"count":v["count"], "flagged":v["flagged"], "flag_rate": v["flagged"]/v["count"] if v["count"] else 0, "abuse_rate": v["abuse_count"]/v["count"] if v["count"] else 0} for g,v in stats.items()}

def load_logs(path=LOG_CSV):
    rows = []
    try:
        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
    except FileNotFoundError:
        print("No logs found at", path)
    return rows

if __name__ == "__main__":
    rows = load_logs()
    if not rows:
        print("No rows to analyze")
    else:
        import json
        print(json.dumps(per_group_stats(rows), indent=2))
