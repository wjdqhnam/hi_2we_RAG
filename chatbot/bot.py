import json
import re
import os
import sys
import threading
import time

import anthropic

import prompts
from search import Searcher, run

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "contest"))
import llm  # noqa: E402,F401  (contest/.env 의 ANTHROPIC_API_KEY 를 읽는다)

DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FAST = "claude-haiku-5-5"
# 1주차와 같이 기본은 haiku. 비교 평가 때만 CHAT_MODEL 환경변수로 바꾼다
MODEL_MAIN = os.environ.get("CHAT_MODEL", "claude-haiku-5-5")
MAIN_EFFORT = os.environ.get("CHAT_EFFORT", "medium")
# USD / 1M tokens (입력, 캐시 쓰기, 캐시 읽기, 출력)
PRICE = {"claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50), "claude-sonnet-5-5": (2.0, 2.5, 0.10, 10.0),
         "claude-opus-5-5": (4.0, 5.0, 0.20, 20.0)}
MAX_SEARCH = 3
RECENT_TURNS = 3
CONTRACTS = json.load(open(os.path.join(DIR, "contracts.json"), encoding="utf-8"))


def new_session(customer_id=""):
    return {"customer_id": customer_id, "history": [],
            "state": {"riders": [], "treatment": "", "incident_timing": "", "confirmed_facts": []}}


# 글자 2-gram 기준으로 문장이 근거 원문에 얼마나 들어 있는지 (0~1)
def overlap(line, text):
    g = lambda x: {x[i:i + 2] for i in range(len(x) - 1)}
    a, b = g(re.sub(r"\s|\[S\d+\]|\*", "", line)), g(re.sub(r"\s", "", text))
    return len(a & b) / max(1, len(a))


# 줄마다 붙인 [S번호] 원문에 그 내용이 없고 다른 근거에 분명히 있으면 번호를 그 근거로 바꾼다
def fix_line_cites(answer, sources):
    lines = answer.splitlines()
    for i, line in enumerate(lines):
        tags = [t for t in re.findall(r"\[(S\d+)\]", line) if t in sources]
        if not tags or len(re.sub(r"\s|\[S\d+\]", "", line)) < 15:
            continue
        cur = max(overlap(line, sources[t]["text"]) for t in tags)
        best = max(sources, key=lambda k: overlap(line, sources[k]["text"]))
        if overlap(line, sources[best]["text"]) >= 0.6 and overlap(line, sources[best]["text"]) - cur >= 0.2:
            lines[i] = re.sub(r"\[S\d+\](\s*\[S\d+\])*", f"[{best}]", line)
    return "\n".join(lines)


class Bot:
    def __init__(self, searcher=None):
        self.S = searcher or Searcher()
        self.client = anthropic.Anthropic(max_retries=5)
        # GPU 모델은 하나를 여러 요청이 나눠 쓰므로 검색만 한 번에 하나씩 실행한다
        self.lock = threading.Lock()

    # 모든 LLM 호출을 여기로 모아 단계별 토큰·캐시·소요 시간·비용을 남긴다 (1주차 call_json의 usage 기록과 같은 방식)
    def call(self, stage, usage, model, **kw):
        t = time.perf_counter()
        if model == MODEL_FAST:
            r = self.client.messages.create(model=model, **kw)
        else:
            # haiku 이외 모델은 거절 시 서버측 fallback을 켠다
            r = self.client.beta.messages.create(model=model, betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
        u = r.usage
        p = PRICE.get(model, PRICE[MODEL_FAST])
        rec = {"stage": stage, "model": model, "in": u.input_tokens, "out": u.output_tokens,
               "cache_read": u.cache_read_input_tokens or 0, "cache_write": u.cache_creation_input_tokens or 0,
               "ms": round((time.perf_counter() - t) * 1000)}
        rec["usd"] = round((rec["in"] * p[0] + rec["cache_write"] * p[1] + rec["cache_read"] * p[2] + rec["out"] * p[3]) / 1e6, 6)
        usage.append(rec)
        return r

    # 2·3단계: 앞선 대화를 반영한 독립 검색 질문 + 의도 분류 (haiku, JSON Schema 출력)
    def analyze(self, sess, question, usage):
        user = f"# 대화 상태\n{self.state_text(sess)}\n\n# 최근 대화\n{self.recent_text(sess)}\n\n# 질문\n{question}"
        r = self.call("analyze", usage, MODEL_FAST, max_tokens=2000,
                      system=[{"type": "text", "text": prompts.REWRITE_SYSTEM, "cache_control": {"type": "ephemeral"}}],
                      messages=[{"role": "user", "content": user}],
                      output_config={"effort": "low", "format": {"type": "json_schema", "schema": prompts.REWRITE_SCHEMA}})
        return json.loads(next(b.text for b in r.content if b.type == "text"))

    def state_text(self, sess):
        st = sess["state"]
        parts = [f"상담 고객 ID: {sess['customer_id']} (계약 정보는 get_contract로 조회)" if sess["customer_id"] else ""]
        parts += [f"특약: {', '.join(st['riders'])}" if st["riders"] else "",
                  f"치료: {st['treatment']}" if st["treatment"] else "",
                  f"발생 시점: {st['incident_timing']}" if st["incident_timing"] else ""]
        parts += [f"확인된 사실: {f}" for f in st["confirmed_facts"][-6:]]
        return "\n".join(p for p in parts if p) or "없음"

    # Context Engineering: 전체 대화 대신 최근 몇 턴의 질문과 결론만 보낸다
    def recent_text(self, sess):
        h = sess["history"][-RECENT_TURNS:]
        # 챗봇이 되물은 질문은 답변 끝에 있어 잘리기 쉬우므로 따로 붙인다
        return "\n".join(f"고객: {t['question']}\n챗봇: {t['answer'][:300]}" + (f"\n챗봇이 되물음: {t['result']['follow_up_question']}" if t['result'].get('follow_up_question') else "") for t in h) or "없음"

    def run_tool(self, name, args, sources):
        if name == "search_policy":
            with self.lock:
                res = self.S.search(args["query"], k=min(max(args.get("k", 5), 3), 8), rider=args.get("rider") or None)
            lines = []
            for c in res:
                sid = f"S{len(sources) + 1}"
                sources[sid] = c
                lines.append(f"[{sid}] {run.short(c['section'])} / {c['clause'] or '-'} (p.{c['page_start']}"
                             f"{'-' + str(c['page_end']) if c['page_end'] != c['page_start'] else ''}, 관련도 {c['score']})\n{c['text']}")
            return "\n\n".join(lines) or "검색 결과 없음"
        if name == "get_clause":
            c = self.S.get_clause(args["section"], args["clause"])
            if not c:
                return f"'{args['section']}'에서 '{args['clause']}' 조항을 찾지 못했습니다."
            sid = f"S{len(sources) + 1}"
            sources[sid] = {**c, "score": None}
            return f"[{sid}] {run.short(c['section'])} / {c['clause']} (p.{c['page_start']}-{c['page_end']})\n{c['text']}"
        if name == "get_contract":
            c = CONTRACTS.get(args["customer_id"].strip().upper())
            return json.dumps(c, ensure_ascii=False) if c else f"고객 ID {args['customer_id']} 계약 정보 없음"
        return f"알 수 없는 도구: {name}"

    # 4~7단계: 도구 호출로 약관 검색 → 근거 판정·조건 대조 → JSON 답변
    def answer(self, sess, question, a, usage):
        user = (f"# 대화 상태\n{self.state_text(sess)}\n\n# 최근 대화\n{self.recent_text(sess)}\n\n"
                f"# 이번 질문 분석\n검색 질문: {a['standalone_query']}\n의도: {a['intent']}\n특약: {a['rider'] or '없음'}\n\n")
        sources, calls = {}, []
        # haiku가 검색 없이 바로 답하는 경우가 있어(v1에서 36턴 중 10턴) 첫 검색은 코드가 재작성 질문으로 실행하고, 근거를 질문 바로 앞에 둔다
        args = {"query": a["standalone_query"] or question, "k": 5, "rider": a["rider"]}
        t = time.perf_counter()
        first = self.run_tool("search_policy", args, sources)
        calls.append({"name": "search_policy", "input": args, "ms": round((time.perf_counter() - t) * 1000), "is_error": False, "auto": True})
        user += f"# 근거 (search_policy 결과)\n{first}\n\n# 질문\n{question}"
        messages = [{"role": "user", "content": user}]
        for _ in range(MAX_SEARCH + 2):
            r = self.call("answer", usage, MODEL_MAIN, max_tokens=16000,
                          system=[{"type": "text", "text": prompts.ANSWER_SYSTEM, "cache_control": {"type": "ephemeral"}}],
                          tools=prompts.TOOLS, messages=messages,
                          output_config={"effort": MAIN_EFFORT, "format": {"type": "json_schema", "schema": prompts.ANSWER_SCHEMA}})
            if r.stop_reason == "refusal":
                return None, sources, calls
            if r.stop_reason != "tool_use":
                text = next((b.text for b in r.content if b.type == "text"), "")
                return json.loads(text) if text else None, sources, calls
            messages.append({"role": "assistant", "content": r.content})
            results = []
            for b in r.content:
                if b.type != "tool_use":
                    continue
                t = time.perf_counter()
                if sum(c["name"] == "search_policy" for c in calls) >= MAX_SEARCH and b.name == "search_policy":
                    out, err = "검색 횟수 상한(3회)에 도달했습니다. 지금까지의 근거로 답하세요.", True
                else:
                    try:
                        out, err = self.run_tool(b.name, b.input, sources), False
                    except Exception as e:
                        out, err = f"Error: {e}", True
                calls.append({"name": b.name, "input": b.input, "ms": round((time.perf_counter() - t) * 1000), "is_error": err})
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": err})
            messages.append({"role": "user", "content": results})
        return None, sources, calls

    def turn(self, sess, question):
        t0 = time.time()
        usage = []
        a = self.analyze(sess, question, usage)
        if a["intent"] == "약관외":
            out = {"answer_status": "out_of_scope", "evidence_score": 0, "condition_checks": [], "citations": [],
                   "answer": "죄송하지만 이 질문은 보험 약관으로 안내해 드릴 수 있는 내용이 아닙니다. 치아보험 보장이나 청구에 대해 물어봐 주세요.",
                   "follow_up_question": "", "customer_script": "", "state_update": None}
            sources, calls = {}, []
        elif a["needs_clarification"]:
            out = {"answer_status": "need_info", "evidence_score": 0, "condition_checks": [], "citations": [],
                   "answer": a["clarify_question"], "follow_up_question": "",
                   "customer_script": "", "state_update": None}
            sources, calls = {}, []
        else:
            out, sources, calls = self.answer(sess, question, a, usage)
            if out is None:
                out = {"answer_status": "need_info", "evidence_score": 0, "condition_checks": [], "citations": [],
                       "answer": "답변을 만들지 못했습니다. 질문을 바꿔 다시 시도해 주세요.",
                       "follow_up_question": "", "customer_script": "", "state_update": None}
        out = self.guard(out, sources, question)
        if out.get("state_update"):
            st, upd = sess["state"], out["state_update"]
            st["riders"] = list(dict.fromkeys(st["riders"] + upd["riders"]))
            st["treatment"] = upd["treatment"] or st["treatment"]
            st["incident_timing"] = upd["incident_timing"] or st["incident_timing"]
            st["confirmed_facts"] = list(dict.fromkeys(st["confirmed_facts"] + upd["confirmed_facts"]))
        cited = {c["source_id"] for c in out["citations"]}
        rec = {"question": question, "analysis": a, "answer": out["answer"], "result": out, "tool_calls": calls,
               "sources": [{"id": k, **v, "cited": k in cited} for k, v in sources.items()],
               "sec": round(time.time() - t0, 1), "model": MODEL_MAIN, "usage": usage,
               "usd": round(sum(u["usd"] for u in usage), 6)}
        sess["history"].append(rec)
        return rec

    # 인용 검증: 받은 적 없는 근거 번호는 지우고, 근거 없이 답한 경우 답변을 보류한다
    def guard(self, out, sources, question=""):
        out["citations"] = [c for c in out["citations"] if c["source_id"] in sources]
        # 용어 풀이도 받은 적 없는 근거 번호는 비워, 화면에서 없는 조항으로 연결되지 않게 한다
        for g in out.get("glossary") or []:
            if g["source_id"] not in sources:
                g["source_id"] = ""
        out["answer"] = fix_line_cites(out["answer"], sources)
        # 답변 본문에만 [S번호]로 적고 citations에서 빠뜨린 근거도 인용으로 넣는다
        listed = {c["source_id"] for c in out["citations"]}
        for sid in dict.fromkeys(re.findall(r"\[(S\d+)\]", out["answer"])):
            if sid in sources and sid not in listed:
                out["citations"].append({"source_id": sid, "quote": ""})
        if not out["answer"].strip():
            out["answer"] = out["follow_up_question"] or "답변을 만들지 못했습니다. 질문을 바꿔 다시 시도해 주세요."
        # 약관 밖 답변은 근거가 없으므로 모델이 덧붙인 상품 설명을 버리고 고정 문구로 안내한다
        if out["answer_status"] == "out_of_scope" and sources:
            out.update(citations=[], condition_checks=[], evidence_score=0, follow_up_question="", glossary=[],
                       answer=f"**결론**: 문의하신 「{question}」은(는) 이 치아보험 약관에서 보장 조항을 찾을 수 없어 안내해 드리기 어렵습니다.\n\n**확인할 점**: 가입하신 다른 보험 상품의 약관을 확인하시거나 고객센터로 문의해 주세요.",
                       customer_script="이 치아보험 약관에는 해당 보장 조항이 없습니다.")
        if out["answer_status"] in ("answered", "partial") and (not out["citations"] or out["evidence_score"] == 0):
            out["answer_status"] = "need_info"
            out["answer"] = "약관에서 이 질문에 답하는 근거 조항을 찾지 못해 답변을 보류합니다.\n\n" + out["answer"]
        return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    bot = Bot()
    sess = new_session("C001")
    for q in ["이 고객 크라운 치료 받으면 보험금 나오나요?", "그럼 1년에 몇 개까지 돼요?", "보장개시일 전에 진단받은 치아면요?"]:
        r = bot.turn(sess, q)
        print(f"\n### {q}  ({r['sec']}s, 검색 {len(r['tool_calls'])}회, {r['result']['answer_status']}/{r['result']['evidence_score']})")
        print("재작성:", r["analysis"]["standalone_query"])
        print(r["answer"])
        print("인용:", [(s["id"], run.short(s["section"]), s["page_start"]) for s in r["sources"] if s["cited"]])
        print("usage:", [(u["stage"], u["cache_read"], u["ms"]) for u in r["usage"]], f"${r['usd']}")
        assert r["result"]["answer_status"] == "out_of_scope" or r["result"]["citations"] or r["result"]["answer_status"] == "need_info"
