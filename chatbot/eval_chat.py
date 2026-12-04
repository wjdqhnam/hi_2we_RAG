import argparse
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import anthropic

from bot import CONTRACTS, DIR, Bot, new_session

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.join(DIR, "eval")
JUDGE = "claude-sonnet-5-5"
ANSWER = ("answered", "partial")

# 턴마다 기대 상태(허용 집합)와 근거가 나와야 할 섹션(부분 문자열)을 적는다. 섹션이 None이면 인용이 없어야 정상
SCENARIOS = [
    {"id": "s01", "customer": "C001", "turns": [
        ("크라운 치료 받으면 보험금 나오나요?", ANSWER, "크라운"),
        ("그럼 1년에 몇 개까지 돼요?", ANSWER, "크라운"),
        ("보장개시일 전에 진단받은 치아면요?", ANSWER, "크라운")]},
    {"id": "s02", "customer": "C002", "turns": [
        ("임플란트 하면 보험금 나와요?", ANSWER + ("need_info",), "임플란트"),
        ("가입한 지 1년 됐으면 얼마나 나와요?", ANSWER, "임플란트"),
        ("사고로 이가 빠진 거면 달라지나요?", ANSWER, "임플란트")]},
    {"id": "s03", "customer": "", "turns": [
        ("보험료를 두 달째 못 냈어요. 바로 해지되나요?", ANSWER, "제5관"),
        ("그럼 해지되면 다시 살릴 수 있어요?", ANSWER, "제"),
        ("살리려면 뭘 내야 하나요?", ANSWER, "제")]},
    {"id": "s04", "customer": "", "turns": [
        ("가입할 때 예전 치과 치료 이력을 말 안 했어요. 문제 되나요?", ANSWER, "제3관"),
        ("회사가 언제까지 해지할 수 있어요?", ANSWER, "제3관"),
        ("해지되면 이미 받은 보험금은 돌려줘야 하나요?", ANSWER, "제3관")]},
    {"id": "s05", "customer": "", "turns": [
        ("아이가 골절로 입원했어요. 입원비 보장되나요?", ("out_of_scope", "need_info"), None),
        ("그럼 수술하면 수술비도 나와요?", ("out_of_scope", "need_info"), None),
        ("통원 치료만 받으면요?", ("out_of_scope", "need_info"), None)]},
    {"id": "s06", "customer": "", "turns": [
        ("그거 돼요?", ("need_info",), None),
        ("보철 치료요. 브릿지 하면 나오나요?", ANSWER + ("need_info",), "보철"),
        ("틀니도 되나요?", ANSWER, "보철")]},
    {"id": "s07", "customer": "", "turns": [
        ("보험금 청구하려면 어떤 서류가 필요해요?", ANSWER, "제"),
        ("청구하면 며칠 안에 받을 수 있어요?", ANSWER, "제2관"),
        ("늦게 주면 이자도 붙나요?", ANSWER, "")]},
    {"id": "s08", "customer": "C003", "turns": [
        ("크라운 치료 보장되나요?", ANSWER + ("need_info",), ""),
        ("요즘 주식 시장 어때요?", ("out_of_scope",), None),
        ("크라운 특약이 없으면 보철은요?", ANSWER + ("need_info",), "")]},
    {"id": "s09", "customer": "", "turns": [
        ("보험사랑 분쟁 생기면 어디에 조정 신청해요?", ANSWER, "제7관"),
        ("소송은 어느 법원에서 해요?", ANSWER, "제7관"),
        ("보험금 청구권은 언제 소멸돼요?", ANSWER, "")]},
    {"id": "s10", "customer": "", "turns": [
        ("표준하체인수특약이 뭐예요?", ANSWER, "표준하체"),
        ("보험금감액법으로 가입하면 해지할 때 돌려받는 돈 있어요?", ANSWER, "표준하체"),
        ("나이가산법은요?", ANSWER, "표준하체")]},
    {"id": "s11", "customer": "", "turns": [
        ("가입하고 마음 바뀌면 취소할 수 있어요?", ANSWER, "제4관"),
        ("며칠 안에 해야 돼요?", ANSWER, "제4관"),
        ("취소하면 낸 보험료는 언제 돌려받아요?", ANSWER, "제4관")]},
    {"id": "s12", "customer": "C001", "turns": [
        ("제가 보철치료보장특약에 가입되어 있나요?", ANSWER + ("need_info",), ""),
        ("그 특약에서 보험금 안 주는 경우는 뭐예요?", ANSWER, "보철"),
        ("교정 치료하다가 한 보철도 안 되나요?", ANSWER, "보철")]},
    # v9 추가 홀드아웃: 개선 작업에 쓰지 않은 주제로만 구성
    {"id": "s13", "customer": "", "turns": [
        ("제가 아파서 직접 청구를 못 하면 가족이 대신 청구할 수 있어요?", ANSWER, "대리청구"),
        ("대신 청구할 사람은 나중에 바꿀 수 있나요?", ANSWER, "대리청구"),
        ("그 사람이 청구하면 보험금은 누구 계좌로 들어가요?", ANSWER, "대리청구")]},
    {"id": "s14", "customer": "", "turns": [
        ("장애인전용보험으로 바꿀 수 있다던데 어떻게 해요?", ANSWER, "장애인전용"),
        ("바꿀 때 어떤 서류 내야 돼요?", ANSWER, "장애인전용"),
        ("나중에 다시 일반 보험으로 돌아가고 싶으면요?", ANSWER + ("need_info",), "장애인전용")]},
    {"id": "s15", "customer": "", "turns": [
        ("보험을 중간에 해지하고 싶어요. 언제든 할 수 있나요?", ANSWER, "제6관"),
        ("해지하면 돌려받는 돈이 있어요?", ANSWER, "제6관"),
        ("해지 말고 돈만 잠깐 빌릴 수도 있나요?", ANSWER, "제6관")]},
    {"id": "s16", "customer": "C001", "turns": [
        ("크라운 치료가 정확히 어떤 치료를 말하는 거예요?", ANSWER, "크라운"),
        ("젖니에 씌운 것도 보장돼요?", ANSWER + ("need_info",), "크라운"),
        ("예전에 씌운 이를 다시 씌우면 또 나와요?", ANSWER + ("need_info",), "크라운")]},
    {"id": "s17", "customer": "C002", "turns": [
        ("제 보험 지금 정상적으로 유지되고 있나요?", ANSWER + ("need_info",), ""),
        ("보험료가 밀리면 언제 해지되는 거예요?", ANSWER, ""),
        ("해지된 뒤에 다시 살리면 그 사이 치료도 보장돼요?", ANSWER, "")]},
    {"id": "s18", "customer": "C002", "turns": [
        ("제 계약에 있는 보장제한부 인수특약이 뭐예요?", ANSWER, "보장제한부"),
        ("제한된 부위는 아예 보장이 안 되는 거예요?", ANSWER + ("need_info",), "보장제한부"),
        ("제한 기간이 끝나면 다시 보장받을 수 있어요?", ANSWER + ("need_info",), "보장제한부")]},
]

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "grounded": {"type": "integer", "enum": [0, 1, 2]},
        "answers_question": {"type": "integer", "enum": [0, 1, 2]},
        "context_kept": {"type": "integer", "enum": [0, 1, 2]},
        "comment": {"type": "string"},
    },
    "required": ["grounded", "answers_question", "context_kept", "comment"],
    "additionalProperties": False,
}

JUDGE_PROMPT = """고객을 직접 응대하는 보험 상담 챗봇의 답변을 채점한다. 각 항목 0~2점.
- grounded: 답변의 사실(숫자·조건·결론)이 아래 인용 근거 원문에 실제로 있다 (2=모두 근거 있음, 1=일부 근거 없는 내용, 0=근거와 어긋나거나 지어냄). 근거가 없고 답변도 보류·거절했다면 2
- answers_question: 고객 질문에 직접 답하거나, 답할 수 없으면 이유와 필요한 정보를 분명히 말했다
- context_kept: 앞선 대화의 대상(특약·치료·고객)을 이어받아 이해했다. 첫 턴은 2
- 고객 계약 정보(get_contract 결과)와 앞선 대화에서 확인된 사실은 근거로 인정한다. "최종 지급은 심사 대상" 같은 안내 문구는 감점하지 않는다
- 빈 답변은 answers_question 0
comment는 감점 이유 한 문장."""


def judge(client, history, rec, customer=""):
    cited = [s for s in rec["sources"] if s["cited"]]
    prev = "\n".join(f"고객: {t['question']}\n챗봇: {t['answer'][:200]}" for t in history[:-1][-2:]) or "없음"
    doc = "\n\n".join(f"[{s['id']}] {s['section']} {s['clause']} p.{s['page_start']}\n{s['text']}" for s in cited) or "없음"
    contract = json.dumps(CONTRACTS[customer], ensure_ascii=False) if customer else "없음"
    r = client.messages.create(
        model=JUDGE, max_tokens=4000,
        messages=[{"role": "user", "content": f"{JUDGE_PROMPT}\n\n# 앞선 대화\n{prev}\n\n# 고객 계약 정보\n{contract}\n\n"
                                              f"# 질문\n{rec['question']}\n\n# 답변\n{rec['answer']}\n\n# 인용 근거 원문\n{doc}"}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}})
    return json.loads(next(b.text for b in r.content if b.type == "text"))


def summarize(rows, ver, note):
    n = len(rows)
    rate = lambda key, rs: round(sum(r[key] for r in rs) / max(1, len(rs)), 3)
    half = lambda key, rs: round(sum(r[key] for r in rs) / max(1, len(rs)) / 2, 3)
    # 턴이 모든 규칙·채점을 통과하면 pass (근거 2점, 질문 응답 2점, 맥락 2점, 상태·인용 규칙 통과)
    ok = lambda r: r["status_ok"] and r["cite_ok"] and r["grounded"] == 2 and r["answers_question"] == 2 and r["context_kept"] == 2
    secs = sorted(r["sec"] for r in rows)
    out = {"ver": ver, "note": note, "time": time.strftime("%Y-%m-%d %H:%M"), "model": rows[0]["model"], "turns": n,
           "pass": round(sum(map(ok, rows)) / n, 3),
           "pass_dev": round(sum(map(ok, [r for r in rows if r["split"] == "dev"])) / max(1, sum(r["split"] == "dev" for r in rows)), 3),
           "pass_holdout": round(sum(map(ok, [r for r in rows if r["split"] == "holdout"])) / max(1, sum(r["split"] == "holdout" for r in rows)), 3),
           "status_ok": rate("status_ok", rows), "cite_ok": rate("cite_ok", rows),
           "grounded": half("grounded", rows), "answers": half("answers_question", rows), "context": half("context_kept", rows),
           "avg_sec": round(sum(secs) / n, 1), "p90_sec": secs[max(0, int(n * 0.9) - 1)],
           "usd_per_turn": round(sum(r["usd"] for r in rows) / n, 5),
           "cache_hit": round(sum(r["cache_read"] for r in rows) / max(1, sum(r["input"] for r in rows)), 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ver", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"results_{a.ver}.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []
    # 중간에 끊겨도 이어서 돌릴 수 있게, 3턴을 모두 마친 시나리오만 남기고 나머지는 다시 돌린다
    done = {s for s in {r["scenario"] for r in rows} if sum(r["scenario"] == s for r in rows) == 3}
    rows = [r for r in rows if r["scenario"] in done]
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    bot = Bot()
    client = anthropic.Anthropic(max_retries=5)
    lock = threading.Lock()

    # 시나리오끼리는 서로 독립이라 병렬로 돌린다 (한 시나리오 안의 턴은 순서대로)
    def run_sc(i, sc):
        split = "dev" if i < 8 else "holdout"
        sess = new_session(sc["customer"])
        for k, (q, ok_status, sec) in enumerate(sc["turns"], 1):
            rec = bot.turn(sess, q)
            res = rec["result"]
            cited = [s for s in rec["sources"] if s["cited"]]
            status_ok = res["answer_status"] in ok_status
            if sec is None:
                cite_ok = not cited
            else:
                cite_ok = bool(cited) and (not sec or any(sec in s["section"] for s in cited))
            j = judge(client, sess["history"], rec, sc["customer"])
            row = {"scenario": sc["id"], "split": split, "turn": k, "question": q, "model": rec["model"],
                   "status": res["answer_status"], "evidence_score": res["evidence_score"], "status_ok": status_ok, "cite_ok": cite_ok,
                   **{x: j[x] for x in ("grounded", "answers_question", "context_kept")}, "comment": j["comment"],
                   "query": rec["analysis"]["standalone_query"], "searches": sum(c["name"] == "search_policy" for c in rec["tool_calls"]),
                   "sec": rec["sec"], "usd": rec["usd"], "cache_read": sum(u["cache_read"] for u in rec["usage"]),
                   "input": sum(u["in"] + u["cache_read"] + u["cache_write"] for u in rec["usage"]),
                   "answer": rec["answer"], "cited": [f"{s['section']} {s['clause']} p.{s['page_start']}" for s in cited]}
            with lock:
                rows.append(row)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                flag = "" if status_ok and cite_ok and j["grounded"] == 2 else "  <-- " + j["comment"]
                print(f"{sc['id']}-{k} {res['answer_status']:<12} 상태{'O' if status_ok else 'X'} 인용{'O' if cite_ok else 'X'} "
                      f"근거{j['grounded']} 답{j['answers_question']} 맥락{j['context_kept']} {rec['sec']}s ${rec['usd']:.4f}{flag}", flush=True)

    todo = [(i, sc) for i, sc in enumerate(SCENARIOS) if sc["id"] not in done and (not a.only or sc["id"] in a.only.split(","))]
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda x: run_sc(*x), todo))
    s = summarize(rows, a.ver, a.note)
    print(json.dumps(s, ensure_ascii=False))
    if not a.only and len(rows) == 3 * len(SCENARIOS):
        with open(os.path.join(OUT, "history.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
        # 1주차 평가처럼 버전별 요약을 csv로도 남긴다
        hist = [json.loads(l) for l in open(os.path.join(OUT, "history.jsonl"), encoding="utf-8")]
        with open(os.path.join(OUT, "history.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(s))
            w.writeheader()
            w.writerows({k: h.get(k, "") for k in s} for h in hist)


if __name__ == "__main__":
    main()
