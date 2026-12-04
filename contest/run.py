import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter

import numpy as np

import llm

from prep import DIR

sys.stdout.reconfigure(encoding="utf-8")
CHUNKS = os.path.join(DIR, "chunks.json")
CACHE = os.path.join(DIR, "cache")
TEMPLATE = os.path.join(DIR, "submission_template.json")
EVAL = os.path.join(DIR, "eval_set.json")
RUNLOG = os.path.join(DIR, "runs.jsonl")


# 대회 채점과 같은 방식: NFKC → 글자·숫자만 남김 → bigram coverage
def bigrams(s):
    s = "".join(c for c in unicodedata.normalize("NFKC", s) if unicodedata.category(c)[0] in "LN")
    return Counter(s[i:i + 2] for i in range(len(s) - 1))


def coverage(gold, passage):
    g, p = bigrams(gold), bigrams(passage[:500])
    return sum(min(v, p[k]) for k, v in g.items()) / max(1, sum(g.values()))


def short(sec):
    return re.sub(r"\(무배당, 갱신형\)", "", sec).strip()


def rider_in(question, chunks):
    q = re.sub(r"\s", "", unicodedata.normalize("NFKC", question))
    names = {c["section"] for c in chunks if "특약" in c["section"]}
    norm = lambda s: re.sub(r"\s", "", unicodedata.normalize("NFKC", s))
    # 실제 질문은 "보철치료보장특약"처럼 A10·Ⅱ 접미사를 빼고 부르므로 접미사 없는 이름도 인정한다
    hits = [n for n in names if norm(short(n)) in q or not STRICT_RIDER and re.sub(r"(A10|II|Ⅱ)$", "", norm(short(n))) in q]
    return max(hits, key=len) if hits else None


PLAIN = False
ALL_EVAL = True
STRICT_RIDER = os.environ.get("STRICT_RIDER") == "1"
# 과제 정답은 "약관 본문"에 있으므로 앞쪽 요약·안내 섹션(1~31쪽)은 순위를 뒤로 미룬다
FRONT = {"앞부분", "약관 가이드북", "약관 요약서", "주요보험용어 해설", "가입부터 지급까지 쉽게 찾기!"}


def index_text(c):
    if PLAIN:
        return c["text"]
    return f"{short(c['section'])} {c['clause']}\n{c['text']}"


def dense_scores(model_name, chunks, questions, prefix):
    import torch
    from sentence_transformers import SentenceTransformer
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.md5((model_name + "".join(index_text(c) for c in chunks)).encode()).hexdigest()[:10]
    path = os.path.join(CACHE, f"emb_{key}.npy")
    model = SentenceTransformer(model_name, device="cuda" if torch.cuda.is_available() else "cpu",
                                model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 512
    dp, qp = ("passage: ", "query: ") if prefix else ("", "")
    if os.path.exists(path):
        D = np.load(path)
    else:
        D = model.encode([dp + index_text(c) for c in chunks], normalize_embeddings=True, batch_size=16)
        np.save(path, D)
    Q = model.encode([qp + q for q in questions], normalize_embeddings=True, batch_size=32)
    return Q @ D.T


_kiwi = None


def tokens(text):
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    return [t.form for t in _kiwi.tokenize(text) if t.tag[0] in "NVXS" and t.tag not in ("SF", "SP", "SS", "SE", "SO", "SW")]


def bm25_scores(chunks, questions):
    from rank_bm25 import BM25Okapi
    bm = BM25Okapi([tokens(index_text(c)) for c in chunks])
    return np.array([bm.get_scores(tokens(q)) for q in questions])


def rrf(score_lists, k=60):
    total = np.zeros_like(score_lists[0])
    for S in score_lists:
        ranks = np.argsort(np.argsort(-S, axis=1), axis=1) + 1
        total += 1.0 / (k + ranks)
    return total


def near_dup(a, b):
    A, B = bigrams(a), bigrams(b)
    inter = sum((A & B).values())
    return inter / max(1, min(sum(A.values()), sum(B.values()))) > 0.85


def rerank_scores(model_name, questions, cands, chunks):
    import torch
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(model_name, device="cuda" if torch.cuda.is_available() else "cpu",
                      model_kwargs={"torch_dtype": torch.float16}, max_length=512)
    pairs = [(q, index_text(chunks[j])) for q, cs in zip(questions, cands) for j in cs]
    sc = np.array(ce.predict(pairs, batch_size=32, show_progress_bar=False), dtype=float)
    out, k = [], 0
    for cs in cands:
        s = sc[k:k + len(cs)]
        k += len(cs)
        out.append((s - s.mean()) / (s.std() + 1e-6))
    del ce
    torch.cuda.empty_cache()
    return out


LLM_CACHE = os.environ.get("LLM_CACHE") or os.path.join(CACHE, "llm_rerank.json")


def llm_order(model, question, cand_ids, chunks, cache):
    effort = os.environ.get("RERANK_EFFORT")
    key = f"{model}{'@' + effort if effort else ''}|{question}|{','.join(map(str, cand_ids))}"
    if key in cache:
        return cache[key]
    docs = "\n\n".join(f"[{k}] ({short(chunks[j]['section'])} / {chunks[j]['clause'] or '-'})\n{chunks[j]['text']}"
                       for k, j in enumerate(cand_ids))
    prompt = ("보험 약관 검색 결과를 다시 정렬해 줘. 질문에 직접 답하는 근거 문장이 들어 있는 문단일수록 앞에 둔다.\n"
              "- 질문이 특정 특약 이름을 말하면 그 특약 문단을 우선한다\n"
              "- 용어 설명만 있거나 주제만 비슷한 문단은 뒤로 보낸다\n"
              f"출력은 문단 번호 JSON 배열만, 관련 높은 순서로 전부: 예 [2,0,1,...]\n\n질문: {question}\n\n{docs}")
    out = llm.ask(prompt, model, effort=effort)
    m = re.search(r"\[[\d,\s]*\]", out)
    order = [x for x in json.loads(m.group(0)) if 0 <= x < len(cand_ids)] if m else []
    order = list(dict.fromkeys(order)) + [k for k in range(len(cand_ids)) if k not in order]
    res = [cand_ids[k] for k in order]
    if m:
        cache[key] = res
    return res


def retrieve(args, chunks, questions, debug=None):
    lists = []
    for name in filter(None, args.dense.split(",")):
        lists.append(dense_scores(name, chunks, questions, "e5" in name))
    if args.bm25:
        lists.append(bm25_scores(chunks, questions))
    S = lists[0] if len(lists) == 1 else rrf(lists)
    riders = [rider_in(q, chunks) for q in questions]
    if args.rider:
        # 질문이 특약을 지정하면 그 특약 청크만 정답이므로 다른 섹션 점수를 깎는다
        for i, r in enumerate(riders):
            if r:
                mask = np.array([c["section"] != r for c in chunks])
                S[i][mask] -= 1e3
    cands = [[int(x) for x in np.argsort(-S[i])[:args.n]] for i in range(len(questions))]
    if debug is not None:
        debug["first"] = [list(c) for c in cands]
    if args.rerank:
        # 리랭커가 여러 개면 질문별 z-score를 평균한다
        scores = [rerank_scores(m, questions, cands, chunks) for m in args.rerank.split(",")]
        for i, cs in enumerate(cands):
            s = sum(sc[i] for sc in scores) / len(scores)
            if args.alpha:
                s = s + args.alpha * (-np.log(np.arange(1, len(cs) + 1)))
            order = list(np.argsort(-s))
            if args.front:
                order.sort(key=lambda o: chunks[cs[o]]["section"] in FRONT)
            if args.rider and riders[i]:
                order.sort(key=lambda o: chunks[cs[o]]["section"] != riders[i])
            cands[i] = [cs[o] for o in order]
    keep = max(5, args.llm)
    out = []
    for cs in cands:
        picked = []
        for j in cs:
            if args.dedup and any(near_dup(chunks[j]["text"], chunks[p]["text"]) for p in picked):
                continue
            picked.append(j)
            if len(picked) == keep:
                break
        out.append(picked)
    if args.llm:
        from concurrent.futures import ThreadPoolExecutor
        cache = json.load(open(LLM_CACHE, encoding="utf-8")) if os.path.exists(LLM_CACHE) else {}
        with ThreadPoolExecutor(8) as ex:
            out = list(ex.map(lambda a: llm_order(args.llm_model, a[0], a[1], chunks, cache), zip(questions, out)))
        json.dump(cache, open(LLM_CACHE, "w", encoding="utf-8"), ensure_ascii=False)
        if args.rider:
            out = [sorted(o, key=lambda j: chunks[j]["section"] != r) if r else o for o, r in zip(out, riders)]
    return [o[:5] for o in out]


def evaluate(chunks, ev, results):
    mrr = h1 = h5 = 0
    fails = []
    for e, picked in zip(ev, results):
        need = e["section"] if e["name_rider"] else None
        rank = next((r for r, j in enumerate(picked, 1)
                     if coverage(e["evidence"], chunks[j]["text"]) >= 0.7 and (not need or chunks[j]["section"] == need)), None)
        if rank:
            mrr += 1 / rank
            h1 += rank == 1
            h5 += 1
        else:
            fails.append(e["id"])
    n = max(1, len(ev))
    return {"MRR@5": round(mrr / n, 4), "Hit@1": round(h1 / n, 4), "Hit@5": round(h5 / n, 4)}, fails


def gold_ceiling(chunks, ev):
    # 청킹만으로 정답을 담을 수 있는 질문 비율 (검색 상한)
    ok = sum(any(coverage(e["evidence"], c["text"]) >= 0.7 and (not e["name_rider"] or c["section"] == e["section"])
                 for c in chunks) for e in ev)
    return round(ok / len(ev), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--chunks", default=CHUNKS)
    ap.add_argument("--dense", default="intfloat/multilingual-e5-small")
    ap.add_argument("--bm25", action="store_true")
    ap.add_argument("--rider", action="store_true")
    ap.add_argument("--rerank", default="")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--front", action="store_true")
    ap.add_argument("--llm", type=int, default=0)
    ap.add_argument("--llm_model", default="claude-haiku-5-5")
    ap.add_argument("--eval", default=EVAL)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    global PLAIN
    PLAIN = args.plain
    if args.dense == "none":
        args.dense = ""

    chunks = json.load(open(args.chunks, encoding="utf-8"))
    ev = [e for e in json.load(open(args.eval, encoding="utf-8")) if ALL_EVAL or e["section"] not in FRONT]
    t0 = time.time()
    res = retrieve(args, chunks, [e["question"] for e in ev])
    split = lambda s: [k for k, e in enumerate(ev) if e.get("split", "dev") == s] or (list(range(len(ev))) if s == "dev" else [])
    metrics, fails = evaluate(chunks, [ev[k] for k in split("dev")], [res[k] for k in split("dev")])
    test, _ = evaluate(chunks, [ev[k] for k in split("test")], [res[k] for k in split("test")]) if split("test") and len(split("dev")) < len(ev) else ({}, [])
    row = {"name": args.name, **metrics, "test": test, "ceiling": gold_ceiling(chunks, ev), "chunks": len(chunks),
           "sec": round(time.time() - t0), "config": {k: v for k, v in vars(args).items() if k not in ("name", "submit")}}
    types = sorted({e["type"] for e in ev if "type" in e})
    if types:
        row["by_type"] = {t: evaluate(chunks, [e for e in ev if e.get("type") == t],
                                      [r for e, r in zip(ev, res) if e.get("type") == t])[0]["MRR@5"] for t in types}
    print(json.dumps(row, ensure_ascii=False))
    print("dev 실패:", " ".join(fails))
    with open(RUNLOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.submit:
        tpl = json.load(open(TEMPLATE, encoding="utf-8"))["results"]
        res = retrieve(args, chunks, [q["question"] for q in tpl])
        results = [{"id": q["id"], "question": q["question"], "contexts": [chunks[j]["text"][:500] for j in picked]}
                   for q, picked in zip(tpl, res)]
        assert sorted(r["id"] for r in results) == [f"q{i:03d}" for i in range(1, 251)]
        assert all(1 <= len(r["contexts"]) <= 5 and all(len(c) <= 500 for c in r["contexts"]) for r in results)
        body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
        assert len(body.encode("utf-8")) <= 3_000_000
        path = os.path.join(DIR, f"submission_{args.name}.json")
        open(path, "w", encoding="utf-8").write(body)
        print(f"제출 파일: {path} ({len(body.encode()) // 1024}KB) · 형식 검사 통과")


if __name__ == "__main__":
    main()
