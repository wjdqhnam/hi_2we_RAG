import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np

import llm

import run
from prep import DIR, HEAD, section_lines, split_long

sys.stdout.reconfigure(encoding="utf-8")
MAX = 500


# 검색 단위: 줄(문단). 200자 넘는 줄은 문장 단위로 쪼갠다
def build_units():
    units = []
    for sec, items in section_lines().items():
        head = ""
        seq = []
        for no, line in items:
            if re.match(r"^제\d+조(의\d+)?\s", line):
                head = line[:40]
            for piece in (split_long(line) if len(line) > 200 else [line]):
                seq.append({"section": sec, "clause": head, "page": no, "text": piece})
        for i, u in enumerate(seq):
            u["pos"] = i
            # 짧은 단위는 뜻이 약하므로 임베딩·BM25에는 앞뒤 한 줄을 붙인다
            ctx = [seq[k]["text"] for k in (i - 1, i, i + 1) if 0 <= k < len(seq)]
            u["ctx"] = "\n".join(ctx)
        units.append(seq)
    return units


# 근거 단위를 가운데 두고 같은 섹션 안에서 앞뒤로 넓혀 500자 passage를 만든다
def window(seq, i):
    lo = hi = i
    text_len = len(seq[i]["text"])
    fwd_ok, back_ok = True, True
    while fwd_ok or back_ok:
        grew = False
        if fwd_ok and hi + 1 < len(seq):
            nxt = seq[hi + 1]["text"]
            # 다음 조항 제목을 만나면 앞으로는 그만 넓힌다
            if HEAD.match(nxt) or text_len + 1 + len(nxt) > MAX:
                fwd_ok = False
            else:
                hi += 1
                text_len += 1 + len(nxt)
                grew = True
        else:
            fwd_ok = False
        if back_ok and lo - 1 >= 0:
            prv = seq[lo - 1]["text"]
            if text_len + 1 + len(prv) > MAX:
                back_ok = False
            else:
                lo -= 1
                text_len += 1 + len(prv)
                grew = True
                # 조항 제목까지 포함했으면 뒤로는 그만 넓힌다
                if HEAD.match(prv):
                    back_ok = False
        else:
            back_ok = False
        if not grew:
            break
    return lo, hi, "\n".join(u["text"] for u in seq[lo:hi + 1])[:MAX]


CTX_CACHE = os.path.join(run.CACHE, "context.json")


def ckey(u):
    return f"{u['section']}|{u['pos']}|{run.hashlib.md5(u['text'].encode()).hexdigest()[:8]}"


# Contextual Retrieval: 섹션 전체를 문서로 주고, 각 단위가 어디에 속해 무엇을 다루는지 짧은 문맥을 만든다
def contextualize(units, workers):
    from concurrent.futures import ThreadPoolExecutor
    cache = json.load(open(CTX_CACHE, encoding="utf-8")) if os.path.exists(CTX_CACHE) else {}

    def one(a):
        doc, u = a
        prompt = (f"<chunk>\n{u['text']}\n</chunk>\n위 chunk는 문서({run.short(u['section'])})의 일부입니다. "
                  "검색이 잘 되도록, 이 chunk가 어느 특약·조항에 속하고 무엇(대상·조건·숫자)을 다루는지 "
                  "한두 문장으로 짧게 설명해 줘. 설명만 출력.")
        return ckey(u), llm.ask(prompt, max_tokens=300, doc=doc).strip()

    for seq in units:
        todo = [u for u in seq if ckey(u) not in cache]
        if not todo:
            continue
        doc = "\n".join(u["text"] for u in seq)
        # 첫 호출로 문서를 캐시에 올린 뒤 나머지를 병렬로 보낸다
        k, v = one((doc, todo[0]))
        cache[k] = v
        with ThreadPoolExecutor(workers) as ex:
            for k, v in ex.map(one, [(doc, u) for u in todo[1:]]):
                cache[k] = v
        json.dump(cache, open(CTX_CACHE, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"문맥 {run.short(seq[0]['section'])[:20]} {len(todo)}개", flush=True)
    return cache


RW_CACHE = os.path.join(run.CACHE, "rewrite.json")


def rewrite(questions):
    cache = json.load(open(RW_CACHE, encoding="utf-8")) if os.path.exists(RW_CACHE) else {}
    todo = [q for q in dict.fromkeys(questions) if q not in cache]
    for s in range(0, len(todo), 10):
        batch = todo[s:s + 10]
        prompt = ("보험 약관 검색용으로 고객 질문을 약관 문장에 가까운 검색어로 바꿔 줘.\n"
                  "- 일상 표현을 약관 용어로 바꾼다 (예: 이를 뽑다→발치, 보험을 되돌리다→청약 철회, 돈을 못 냄→보험료 납입 연체)\n"
                  "- 질문의 조건·숫자·특약 이름은 그대로 둔다\n"
                  "- 한 문장으로, 답은 추측해서 넣지 않는다\n"
                  f"출력은 JSON 배열만: [{{\"i\": 번호, \"q\": \"바꾼 검색어\"}}] (총 {len(batch)}개)\n\n"
                  + "\n".join(f"{k}. {q}" for k, q in enumerate(batch)))
        out = llm.ask(prompt, "claude-haiku-5-5")
        m = re.search(r"\[.*\]", out, re.S)
        for x in json.loads(m.group(0)) if m else []:
            if 0 <= x.get("i", -1) < len(batch):
                cache[batch[x["i"]]] = x["q"]
        json.dump(cache, open(RW_CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    # 재작성에 실패한 질문은 원래 질문을 그대로 쓴다
    return [cache.get(q, q) for q in questions]


def retrieve(args, units, questions):
    flat = [u for seq in units for u in seq]
    seq_of = {id(u): seq for seq in units for u in seq}
    ctxs = contextualize(units, args.workers) if args.context else {}
    view = [{"section": u["section"], "clause": u["clause"], "text": (ctxs.get(ckey(u), "") + "\n" + u["ctx"]).strip()}
            for u in flat]
    lists = [run.dense_scores(args.dense, view, questions, "e5" in args.dense)]
    if args.bm25:
        lists.append(run.bm25_scores(view, questions))
    if args.rewrite:
        # 일상 표현 질문을 약관 용어로 바꾼 질문으로도 검색해 후보를 넓힌다
        rw = rewrite(questions)
        lists.append(run.dense_scores(args.dense, view, rw, "e5" in args.dense))
        if args.bm25:
            lists.append(run.bm25_scores(view, rw))
    S = run.rrf(lists) if len(lists) > 1 else lists[0]
    riders = [run.rider_in(q, view) for q in questions]
    passages, out = [], []
    for qi, q in enumerate(questions):
        s = S[qi].copy()
        if args.rider and riders[qi]:
            s[np.array([u["section"] != riders[qi] for u in flat])] -= 1e3
        cands, seen = [], []
        for j in np.argsort(-s):
            u = flat[int(j)]
            seq = seq_of[id(u)]
            lo, hi, text = window(seq, u["pos"])
            # 이미 만든 창 안에 들어 있는 단위면 건너뛴다
            if any(sec == u["section"] and a <= u["pos"] <= b for sec, a, b in seen):
                continue
            seen.append((u["section"], lo, hi))
            cands.append({"section": u["section"], "clause": u["clause"], "text": text})
            if len(cands) == args.n:
                break
        out.append(cands)
    if args.union:
        # 청크 방식 1차 후보도 같은 풀에 넣어 리랭커가 함께 고르게 한다
        chunks = json.load(open(run.CHUNKS, encoding="utf-8"))
        CS = run.rrf([run.dense_scores(args.dense, chunks, questions, "e5" in args.dense), run.bm25_scores(chunks, questions)])
        for qi in range(len(questions)):
            s = CS[qi].copy()
            if args.rider and riders[qi]:
                s[np.array([c["section"] != riders[qi] for c in chunks])] -= 1e3
            out[qi] += [chunks[int(j)] for j in np.argsort(-s)[:args.n]]
    if args.rerank:
        import torch
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(args.rerank, device="cuda" if torch.cuda.is_available() else "cpu",
                          model_kwargs={"torch_dtype": torch.float16}, max_length=512)
        pairs = [(q, run.index_text(c)) for q, cs in zip(questions, out) for c in cs]
        sc = ce.predict(pairs, batch_size=32, show_progress_bar=False)
        k = 0
        for qi, cs in enumerate(out):
            s = np.array(sc[k:k + len(cs)])
            k += len(cs)
            order = list(np.argsort(-s))
            if args.front:
                order.sort(key=lambda o: cs[o]["section"] in run.FRONT)
            if args.rider and riders[qi]:
                order.sort(key=lambda o: cs[o]["section"] != riders[qi])
            out[qi] = [cs[o] for o in order]
        del ce
        torch.cuda.empty_cache()
    keep = max(5, args.llm)
    tops = []
    for cs in out:
        picked = []
        for c in cs:
            if any(run.near_dup(c["text"], p["text"]) for p in picked):
                continue
            picked.append(c)
            if len(picked) == keep:
                break
        tops.append(picked)
    if args.llm:
        # 청크 방식과 같은 LLM 리랭킹 프롬프트로 상위 후보를 다시 정렬한다
        from concurrent.futures import ThreadPoolExecutor
        cache = json.load(open(run.LLM_CACHE, encoding="utf-8")) if os.path.exists(run.LLM_CACHE) else {}
        def one(a):
            q, picked = a
            ids = [int(run.hashlib.md5(c["text"].encode()).hexdigest()[:8], 16) for c in picked]
            by_id = dict(zip(ids, picked))
            # PSC: 후보 순서를 섞어 여러 번 정렬시키고 Borda 점수로 합쳐 LLM의 위치 편향을 줄인다
            score = {i: 0.0 for i in ids}
            for s in range(max(1, args.psc)):
                perm = ids[:] if s == 0 else random.Random(s).sample(ids, len(ids))
                for rank, i in enumerate(run.llm_order(args.llm_model, q, perm, by_id, cache)):
                    score[i] += len(ids) - rank
            order = sorted(ids, key=lambda i: (-score[i], ids.index(i)))
            return [by_id[i] for i in order]
        # 메모리 부족으로 끊겨도 이어서 할 수 있게 20문항마다 캐시를 저장한다
        done = []
        with ThreadPoolExecutor(args.workers) as ex:
            for s in range(0, len(questions), 20):
                done += list(ex.map(one, zip(questions[s:s + 20], tops[s:s + 20])))
                json.dump(cache, open(run.LLM_CACHE, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"LLM {len(done)}/{len(questions)}", flush=True)
        tops = done
        tops = [sorted(t, key=lambda c: c["section"] != r) if args.rider and r else t for t, r in zip(tops, riders)]
    if getattr(args, "judge", ""):
        # 마지막으로 Top-3 순서만 더 강한 모델에게 다시 정하게 한다
        from concurrent.futures import ThreadPoolExecutor
        cache = json.load(open(run.LLM_CACHE, encoding="utf-8")) if os.path.exists(run.LLM_CACHE) else {}
        def top3(a):
            q, t = a
            k = getattr(args, "judge_k", 3)
            ids = [int(run.hashlib.md5(c["text"].encode()).hexdigest()[:8], 16) for c in t[:k]]
            by_id = dict(zip(ids, t[:k]))
            score = {i: 0.0 for i in ids}
            for s in range(max(1, getattr(args, "judge_psc", 1))):
                perm = ids[:] if s == 0 else random.Random(s).sample(ids, len(ids))
                for rank, i in enumerate(run.llm_order(args.judge, q, perm, by_id, cache)):
                    score[i] += len(ids) - rank
            return [by_id[i] for i in sorted(ids, key=lambda i: (-score[i], ids.index(i)))] + t[k:]
        with ThreadPoolExecutor(args.workers) as ex:
            tops = list(ex.map(top3, zip(questions, tops)))
        json.dump(cache, open(run.LLM_CACHE, "w", encoding="utf-8"), ensure_ascii=False)
        tops = [sorted(t, key=lambda c: c["section"] != r) if args.rider and r else t for t, r in zip(tops, riders)]
    res = []
    for picked in tops:
        picked = picked[:5]
        idx = []
        for c in picked:
            passages.append(c)
            idx.append(len(passages) - 1)
        res.append(idx)
    return passages, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--dense", default="BAAI/bge-m3")
    ap.add_argument("--bm25", action="store_true")
    ap.add_argument("--rider", action="store_true")
    ap.add_argument("--rerank", default="")
    ap.add_argument("--front", action="store_true")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--union", action="store_true")
    ap.add_argument("--llm", type=int, default=0)
    ap.add_argument("--llm_model", default="claude-haiku-5-5")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip_eval", action="store_true")
    ap.add_argument("--rewrite", action="store_true")
    ap.add_argument("--psc", type=int, default=1)
    ap.add_argument("--context", action="store_true")
    ap.add_argument("--judge", default="")
    ap.add_argument("--judge_k", type=int, default=3)
    ap.add_argument("--judge_psc", type=int, default=1)
    ap.add_argument("--eval", default=run.EVAL)
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    units = build_units()
    ev = [e for e in json.load(open(args.eval, encoding="utf-8")) if run.ALL_EVAL or e["section"] not in run.FRONT]
    if args.skip_eval:
        ev = []
    t0 = time.time()
    passages, res = retrieve(args, units, [e["question"] for e in ev]) if ev else ([], [])
    split = lambda s: [k for k, e in enumerate(ev) if e.get("split", "dev") == s] or (list(range(len(ev))) if s == "dev" else [])
    dev, fails = run.evaluate(passages, [ev[k] for k in split("dev")], [res[k] for k in split("dev")])
    test = run.evaluate(passages, [ev[k] for k in split("test")], [res[k] for k in split("test")])[0] if len(split("dev")) < len(ev) else {}
    row = {"name": args.name, **dev, "test": test, "units": sum(map(len, units)), "sec": round(time.time() - t0),
           "config": {k: v for k, v in vars(args).items() if k not in ("name", "submit")}}
    types = sorted({e["type"] for e in ev if "type" in e})
    if types:
        row["by_type"] = {t: run.evaluate(passages, [e for e in ev if e.get("type") == t],
                                          [r for e, r in zip(ev, res) if e.get("type") == t])[0]["MRR@5"] for t in types}
    if ev:
        print(json.dumps(row, ensure_ascii=False))
        with open(run.RUNLOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.submit:
        tpl = json.load(open(run.TEMPLATE, encoding="utf-8"))["results"]
        passages, res = retrieve(args, units, [q["question"] for q in tpl])
        results = [{"id": q["id"], "question": q["question"], "contexts": [passages[j]["text"][:500] for j in r]}
                   for q, r in zip(tpl, res)]
        assert sorted(r["id"] for r in results) == [f"q{i:03d}" for i in range(1, 251)]
        assert all(1 <= len(r["contexts"]) <= 5 and all(len(c) <= 500 for c in r["contexts"]) for r in results)
        body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
        assert len(body.encode("utf-8")) <= 3_000_000
        path = os.path.join(DIR, f"submission_{args.name}.json")
        open(path, "w", encoding="utf-8").write(body)
        print(f"제출 파일: {path} ({len(body.encode()) // 1024}KB) · 형식 검사 통과")


if __name__ == "__main__":
    main()
