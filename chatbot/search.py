import re
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "contest"))
import alt  # noqa: E402
import run  # noqa: E402

DENSE = "BAAI/bge-m3"
RERANK = "BAAI/bge-reranker-v2-m3"


# 대회 검색 시스템(문장 단위 하이브리드 검색 → 500자 창 → 리랭커)을 모델을 한 번만 올려 두고 질문마다 호출한다
class Searcher:
    def __init__(self):
        import torch
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.units = alt.build_units()
        self.flat = [u for seq in self.units for u in seq]
        self.seq_of = {id(u): seq for seq in self.units for u in seq}
        self.view = [{"section": u["section"], "clause": u["clause"], "text": u["ctx"]} for u in self.flat]
        key = hashlib.md5((DENSE + "".join(run.index_text(c) for c in self.view)).encode()).hexdigest()[:10]
        path = os.path.join(run.CACHE, f"emb_{key}.npy")
        if not os.path.exists(path):
            run.dense_scores(DENSE, self.view, ["준비"], False)
        self.D = np.load(path)
        self.emb = SentenceTransformer(DENSE, device=dev, model_kwargs={"torch_dtype": torch.float16})
        self.emb.max_seq_length = 512
        self.bm = BM25Okapi([run.tokens(run.index_text(c)) for c in self.view])
        self.ce = CrossEncoder(RERANK, device=dev, model_kwargs={"torch_dtype": torch.float16}, max_length=512)
        self.riders = sorted({u["section"] for u in self.flat if "특약" in u["section"]})

    def search(self, query, k=5, rider=None, n=30):
        q = self.emb.encode([query], normalize_embeddings=True)
        s = run.rrf([q @ self.D.T, np.array([self.bm.get_scores(run.tokens(query))])])[0]
        rider = self.match_rider(rider) if rider else run.rider_in(query, self.view)
        if rider:
            s[np.array([u["section"] != rider for u in self.flat])] -= 1e3
        cands, seen = [], []
        for j in np.argsort(-s):
            u = self.flat[int(j)]
            seq = self.seq_of[id(u)]
            if any(sec == u["section"] and a <= u["pos"] <= b for sec, a, b in seen):
                continue
            lo, hi, text = alt.window(seq, u["pos"])
            # 창이 항 중간에서 시작하면 번호(⑮ 등)가 잘려 근거 확인이 안 되므로 앞의 항 번호를 붙인다
            mark = next((v["text"][0] for v in reversed(seq[:lo + 1]) if re.match(r"[①-⑳]", v["text"])), "")
            if mark and not text.lstrip().startswith(mark):
                text = f"({mark}항 이어서) {text}"
            seen.append((u["section"], lo, hi))
            cands.append({"section": u["section"], "clause": u["clause"] or seq[lo]["clause"], "text": text,
                          "page_start": seq[lo]["page"], "page_end": seq[hi]["page"]})
            if len(cands) == n:
                break
        sc = self.ce.predict([(query, run.index_text(c)) for c in cands], batch_size=32, show_progress_bar=False)
        out = []
        for o in np.argsort(-sc):
            c = cands[int(o)]
            if rider and c["section"] != rider:
                continue
            if any(run.near_dup(c["text"], p["text"]) for p in out):
                continue
            out.append({**c, "score": round(float(sc[int(o)]), 3)})
            if len(out) == k:
                break
        return out

    # 조항 제목(예: "제3조")으로 해당 조항 전문을 돌려준다
    def get_clause(self, section, clause):
        sec = self.match_section(section)
        if not sec:
            return None
        seq = next(s for s in self.units if s[0]["section"] == sec)
        key = clause.replace(" ", "")
        hit = [u for u in seq if u["clause"] and u["clause"].replace(" ", "").startswith(key)]
        if not hit:
            return None
        return {"section": sec, "clause": hit[0]["clause"], "page_start": hit[0]["page"], "page_end": hit[-1]["page"],
                "text": "\n".join(u["text"] for u in hit)[:3000]}

    def match_rider(self, name):
        n = name.replace(" ", "")
        return next((r for r in self.riders if n in r.replace(" ", "") or run.short(r).replace(" ", "") in n), None)

    def match_section(self, name):
        n = name.replace(" ", "")
        secs = [s[0]["section"] for s in self.units]
        return next((s for s in secs if n in s.replace(" ", "")), None) or self.match_rider(name)


if __name__ == "__main__":
    import time
    sys.stdout.reconfigure(encoding="utf-8")
    t = time.time()
    S = Searcher()
    print(f"로딩 {time.time() - t:.1f}s")
    for q in ["골절로 입원하면 입원비 보장되나요?", "크라운치료보장특약 보험금 지급 사유", "보험료를 안 내면 언제 해지되나요?"]:
        t = time.time()
        r = S.search(q)
        print(f"\n{q} ({time.time() - t:.2f}s)")
        for c in r[:3]:
            print(f"  [{c['score']}] {run.short(c['section'])} / {c['clause'][:20]} p.{c['page_start']}-{c['page_end']} | {c['text'][:60]!r}")
    print(S.get_clause("제1관", "제3조"))
    assert S.search("크라운치료보장특약 보험금 지급 사유")[0]["section"].startswith("크라운")
