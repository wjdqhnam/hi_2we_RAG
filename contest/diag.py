import argparse
import json
import sys
from collections import Counter

import run

sys.stdout.reconfigure(encoding="utf-8")


# 실패 문항을 단계별(1차 검색 / 리랭킹 / 순위 / 청크 경계)로 분류한다
def diagnose(chunks, ev, res, first):
    rows = []
    for e, top, cand in zip(ev, res, first):
        need = e["section"] if e["name_rider"] else None
        ok = lambda j: run.coverage(e["evidence"], chunks[j]["text"]) >= 0.7 and (not need or chunks[j]["section"] == need)
        rank = next((r for r, j in enumerate(top, 1) if ok(j)), None)
        best_cov = max(run.coverage(e["evidence"], chunks[j]["text"]) for j in top[:1])
        if rank == 1:
            kind = "정답 1위"
        elif rank:
            kind = "순위(2~5위)"
        elif any(ok(j) for j in cand):
            kind = "리랭킹 탈락(후보엔 있음)"
        else:
            kind = "1차 검색 실패(후보 30개 밖)"
        if rank != 1 and 0.4 <= best_cov < 0.7:
            kind += " · 1위가 부분 일치(경계)"
        rows.append((e, kind, top, best_cov))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=run.CHUNKS)
    ap.add_argument("--llm", type=int, default=0)
    a = ap.parse_args()
    args = argparse.Namespace(dense="BAAI/bge-m3", bm25=True, rider=True, rerank="BAAI/bge-reranker-v2-m3", n=30,
                              dedup=True, alpha=0.0, front=True, llm=a.llm, llm_model="claude-haiku-5-5")
    chunks = json.load(open(a.chunks, encoding="utf-8"))
    ev = [e for f in (run.EVAL, run.EVAL.replace("eval_set", "eval_typed")) for e in json.load(open(f, encoding="utf-8"))
          if e["section"] not in run.FRONT]
    dbg = {}
    res = run.retrieve(args, chunks, [e["question"] for e in ev], dbg)
    rows = diagnose(chunks, ev, res, dbg["first"])
    print(f"전체 {len(rows)}문항")
    for k, v in Counter(r[1] for r in rows).most_common():
        print(f"  {k}: {v}")
    for e, kind, top, cov in rows:
        if kind != "정답 1위":
            c = chunks[top[0]]
            print(f"\n[{e['id']}] {kind} · 1위 coverage {cov:.2f} · 유형 {e.get('type', '-')}")
            print("  Q:", e["question"])
            print("  정답:", run.short(e["section"]), "|", e["evidence"][:110])
            print("  1위:", run.short(c["section"]), c["clause"][:20], "|", c["text"][:110].replace("\n", " "))


if __name__ == "__main__":
    main()
