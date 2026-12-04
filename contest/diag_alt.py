import argparse
import json
import sys
from collections import Counter

import alt
import run

sys.stdout.reconfigure(encoding="utf-8")


# 문장 중심 방식의 실패를 유형·섹션 일치 여부와 함께 보여 준다
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="eval_v4.json")
    ap.add_argument("--type", default="")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    args = argparse.Namespace(dense="BAAI/bge-m3", bm25=True, rider=True, rerank="BAAI/bge-reranker-v2-m3",
                              front=False, n=30, union=False, rewrite=False, psc=1, context=False, llm=0, llm_model="claude-haiku-5-5", workers=4)
    if a.full:
        # 4차 제출 방식(재작성 + LLM 리랭킹 PSC 3회), 캐시를 재사용한다
        args.rewrite, args.llm, args.psc, args.workers = True, 10, 3, 8
    ev = [e for e in json.load(open(a.eval, encoding="utf-8")) if not a.type or e.get("type") == a.type]
    P, res = alt.retrieve(args, alt.build_units(), [e["question"] for e in ev])
    chunks = json.load(open(run.CHUNKS, encoding="utf-8"))
    c = Counter()
    for e, r in zip(ev, res):
        need = e["section"] if e["name_rider"] else None
        ok = lambda j: run.coverage(e["evidence"], P[j]["text"]) >= 0.7 and (not need or P[j]["section"] == need)
        rank = next((k for k, j in enumerate(r, 1) if ok(j)), None)
        if rank == 1:
            continue
        detected = run.rider_in(e["question"], chunks)
        c[(e.get("type"), "Top5밖" if not rank else "2~5위")] += 1
        top = P[r[0]]
        print(f"\n[{e['id']}] {e.get('type')} rank={rank} · 특약인식={run.short(detected) if detected else '-'}")
        print("  Q:", e["question"][:110])
        print("  정답:", run.short(e["section"])[:22], "|", e["evidence"][:130])
        print(f"  1위 (cov {run.coverage(e['evidence'], top['text']):.2f}):", run.short(top["section"])[:22], "|", top["text"][:130].replace("\n", " / "))
    print("\n", dict(c))


if __name__ == "__main__":
    main()
