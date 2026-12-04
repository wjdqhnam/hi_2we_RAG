import argparse
import json
import os
import sys

import alt
import run

sys.stdout.reconfigure(encoding="utf-8")


# 1위는 a(Hit@1이 높은 쪽)를 따르고, 2위부터 a·b를 번갈아 채워 b만 찾은 정답도 Top-5에 넣는다
def merge(a, b, k=5):
    out = [a[0]] if a else []
    for x, y in zip(a[1:] + [None] * k, b + [None] * k):
        for t in (y, x):
            if t and not any(run.near_dup(t["text"], o["text"]) for o in out):
                out.append(t)
            if len(out) == k:
                return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="eval_v4.json")
    ap.add_argument("--a", default="submission_alt4_fix_llm.json")
    ap.add_argument("--b", default="submission_alt5_rewrite_llm.json")
    ap.add_argument("--out", default="submission_merge_a4_a5.json")
    a = ap.parse_args()
    base = dict(dense="BAAI/bge-m3", bm25=True, rider=True, rerank="BAAI/bge-reranker-v2-m3", front=False, n=30,
                union=False, llm=10, psc=1, context=False, llm_model="claude-haiku-5-5", workers=8)
    ev = json.load(open(a.eval, encoding="utf-8"))
    qs = [e["question"] for e in ev]
    units = alt.build_units()
    res = {}
    for name, rw in (("A", False), ("B", True)):
        P, r = alt.retrieve(argparse.Namespace(**base, rewrite=rw), units, qs)
        res[name] = [[P[j] for j in idx] for idx in r]
    res["merge"] = [merge(x, y) for x, y in zip(res["A"], res["B"])]
    for name, lists in res.items():
        flat = [p for l in lists for p in l]
        idx, k = [], 0
        for l in lists:
            idx.append(list(range(k, k + len(l))))
            k += len(l)
        m, _ = run.evaluate(flat, ev, idx)
        print(name, m)
    # 제출 파일 두 개를 같은 방식으로 합친다
    A = {r["id"]: r for r in json.load(open(a.a, encoding="utf-8"))["results"]}
    B = {r["id"]: r for r in json.load(open(a.b, encoding="utf-8"))["results"]}
    results = []
    for qid, r in A.items():
        ctx = merge([{"text": c} for c in r["contexts"]], [{"text": c} for c in B[qid]["contexts"]])
        results.append({"id": qid, "question": r["question"], "contexts": [c["text"][:500] for c in ctx]})
    assert sorted(r["id"] for r in results) == [f"q{i:03d}" for i in range(1, 251)]
    assert all(1 <= len(r["contexts"]) <= 5 and all(len(c) <= 500 for c in r["contexts"]) for r in results)
    body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
    assert len(body.encode("utf-8")) <= 3_000_000
    open(os.path.join(run.DIR, a.out), "w", encoding="utf-8").write(body)
    print("제출 파일:", os.path.join(run.DIR, a.out), "· 형식 검사 통과")


if __name__ == "__main__":
    main()
