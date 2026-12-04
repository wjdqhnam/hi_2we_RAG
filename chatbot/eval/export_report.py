import json
import os

DIR = os.path.dirname(os.path.abspath(__file__))
CODE = open(os.path.abspath(__file__), encoding="utf-8").read()

# 버전마다 평가에서 찾은 문제와 그래서 바꾼 것 (results_<ver>.jsonl의 채점 코멘트를 읽고 정리)
FINDINGS = {
    "v1": ("기준선", "채점기가 get_contract 계약 정보와 '심사 대상' 안내 문구를 근거 없음으로 감점 → 점수가 실제보다 낮음"),
    "v1b": ("채점 수정 후 기준선", "36턴 중 10턴에서 haiku가 검색 도구를 부르지 않고 바로 답함(검색 0회, 빈 답변 다수)"),
    "v2": ("첫 검색을 코드가 실행, 근거를 질문 앞에 배치", "답변 본문의 [S번호]가 citations에서 빠짐, 골절 질문에 치아 조항으로 답을 만듦"),
    "v3": ("본문 인용 보정 + 치아 무관 질문 out_of_scope", "숫자·가짓수를 원문과 다르게 일반화('세 가지'→'네 가지'), 원문에 없는 단정"),
    "v4": ("원문 그대로 옮기기 + 조건 대조에 원문 quote", "보험 보장 질문인데 약관외로 분류되어 설명 없는 고정 문구로 답함"),
    "v5": ("보험 보장 질문은 답변 단계에서 근거와 함께 안내", "약관 밖 거절에 근거 없는 상품 설명, 계약 정보만으로 보장 단정, 고객 ID 노출, 확인할 점에 원문에 없는 항목"),
    "v6": ("약관 밖 고정 답변, 고객 ID 미노출, 계약 정보로 보장 단정 금지, 개수 확인", "고정 문구가 골절·수술비·주식 질문에 똑같이 반복돼 질문을 짚지 못함 → 통과율 하락"),
    "v7": ("약관 밖 고정 답변에 질문 내용 포함, 보험과 무관한 질문은 기존 안내 유지 (최종)", "남은 감점은 보장개시일 용어 구분, 근거에 없는 조항 번호·확장 등 근거 일치 문제"),
}


def meta(inputs):
    return [{"label": "export_report.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)}]


def load(name):
    return [json.loads(line) for line in open(os.path.join(DIR, name), encoding="utf-8")]


def main():
    hist = [h for h in load("history.jsonl") if h["ver"] in FINDINGS]
    rows = [{"ver": h["ver"], "change": FINDINGS[h["ver"]][0], "finding": FINDINGS[h["ver"]][1],
             **{k: h[k] for k in ("pass", "pass_dev", "pass_holdout", "status_ok", "cite_ok", "grounded", "answers",
                                  "context", "avg_sec", "p90_sec", "usd_per_turn", "cache_hit")}} for h in hist]
    json.dump({"rows": rows, "meta": meta(["history.jsonl"])}, open(os.path.join(DIR, "report_history.json"), "w", encoding="utf-8"), ensure_ascii=False)

    # 모델 비교: opus 평가는 메모리 부족으로 33턴에서 끊겨, haiku(v3)도 같은 11개 시나리오만 비교한다
    opus = load("results_v3-opus.jsonl")
    sc = {r["scenario"] for r in opus}
    haiku = [r for r in load("results_v3.jsonl") if r["scenario"] in sc]
    ok = lambda r: r["status_ok"] and r["cite_ok"] and r["grounded"] == 2 and r["answers_question"] == 2 and r["context_kept"] == 2
    models = []
    for name, rs in (("claude-haiku-5-5", haiku), ("claude-opus-5-5", opus)):
        n = len(rs)
        secs = sorted(r["sec"] for r in rs)
        models.append({"model": name, "turns": n, "pass": round(sum(map(ok, rs)) / n, 3),
                       "grounded": round(sum(r["grounded"] for r in rs) / n / 2, 3),
                       "answers": round(sum(r["answers_question"] for r in rs) / n / 2, 3),
                       "avg_sec": round(sum(secs) / n, 1), "p90_sec": secs[int(n * 0.9) - 1],
                       "usd_per_turn": round(sum(r["usd"] for r in rs) / n, 5)})
    json.dump({"rows": models, "meta": meta(["results_v3.jsonl", "results_v3-opus.jsonl"])},
              open(os.path.join(DIR, "report_models.json"), "w", encoding="utf-8"), ensure_ascii=False)

    turns = []
    for r in sorted(load("results_v7.jsonl"), key=lambda r: (r["scenario"], r["turn"])):
        turns.append({"id": f"{r['scenario']}-{r['turn']}", "split": r["split"], "question": r["question"], "status": r["status"],
                      "pass": "통과" if ok(r) else "감점", "grounded": r["grounded"], "answers": r["answers_question"],
                      "context": r["context_kept"], "sec": r["sec"], "cited": "; ".join(r["cited"][:3]),
                      "comment": "" if ok(r) else r["comment"], "answer": r["answer"][:600]})
    json.dump({"rows": turns, "meta": meta(["results_v7.jsonl"])}, open(os.path.join(DIR, "report_turns.json"), "w", encoding="utf-8"), ensure_ascii=False)
    assert len(rows) == len(FINDINGS) and len(turns) == 36 and len(models) == 2
    print(len(rows), len(models), len(turns))


if __name__ == "__main__":
    main()
