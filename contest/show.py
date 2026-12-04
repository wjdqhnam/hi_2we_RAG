import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.stdin.reconfigure(encoding="utf-8")
for l in sys.stdin:
    if not l.startswith("{"):
        print("   ", l.strip())
        continue
    r = json.loads(l)
    t = r.get("test") or {}
    s = f"{r['name']:<20} dev {r['MRR@5']:.3f}/{r['Hit@1']:.2f}/{r['Hit@5']:.2f}"
    if t:
        s += f"  test {t['MRR@5']:.3f}/{t['Hit@1']:.2f}/{t['Hit@5']:.2f}"
    if "by_type" in r:
        s += "  " + " ".join(f"{k}:{v:.2f}" for k, v in r["by_type"].items())
    print(s + f"  {r['sec']}s")
