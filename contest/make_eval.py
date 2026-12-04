import json
import os
import random
import re
import sys

import llm

from prep import DIR, section_lines

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.join(DIR, "eval_set.json")
N = 200
BATCH = 10
SEED = 7
STYLE = [
    "병원 다닌 이력을 회사에 알리지 않고 가입했다면 나중에 보험금을 못 받을 수도 있나요?",
    "석고붕대로 오래 고정했다가 풀었더니 관절이 뻣뻣해진 경우도 장해로 인정되나요?",
    "특정임플란트치조골이식술치료보장특약A10에서 질병이 원인이라면 가입 후 몇 년까지 보험금이 반으로 깎여 나오나요?",
    "펀드 회계감사 받는 비용은 누가 내나요?",
]


def is_rider(sec):
    return "특약" in sec


def sample(by_sec, rng):
    # 한 문단(줄) 안에서 50~300자를 정답 근거로 쓴다. 긴 문단은 연속 문장 일부만 쓴다
    pool = [(sec, i) for sec, items in by_sec.items() for i in range(len(items))]
    out, used = [], set()
    while len(out) < N:
        sec, i = rng.choice(pool)
        line = by_sec[sec][i][1]
        if len(line) > 300:
            sents = re.split(r"(?<=다\.)\s+", line)
            s = rng.randrange(len(sents))
            ev = ""
            for x in sents[s:]:
                if len(ev) + len(x) > 300:
                    break
                ev = f"{ev} {x}".strip()
        else:
            ev = line
        if not (50 <= len(ev) <= 300) or (sec, i) in used or not re.search(r"[가-힣]{6}", ev):
            continue
        used.add((sec, i))
        out.append({"section": sec, "page": by_sec[sec][i][0], "evidence": ev,
                    "name_rider": is_rider(sec) and rng.random() < 0.3})
    return out


def ask(batch, extra=""):
    items = "\n".join(
        f'{k}. [섹션: {b["section"]}] [특약명 넣기: {"예" if b["name_rider"] else "아니오"}] [유형: {b.get("type", "자유")}]\n근거: {b["evidence"]}'
        for k, b in enumerate(batch))
    prompt = (
        "보험 약관 근거 문장마다 고객이 실제로 물어볼 법한 질문을 하나씩 만들어 줘.\n"
        "- 근거 문장만 보고 답할 수 있어야 한다\n"
        "- 근거 문장을 베끼지 말고 일상 말투로 바꿔 쓴다 (전문 용어는 쉬운 말로)\n"
        "- [특약명 넣기: 예]면 섹션의 특약 이름을 질문에 넣고, 아니오면 특약 이름을 넣지 않는다\n"
        + extra +
        "- 근거만으로 의미 있는 질문을 만들 수 없으면(목록 제목뿐, 문장이 잘려 뜻이 없음 등) ok를 false로\n"
        "- [유형]이 있으면 따른다: 일상표현=용어 없이 본인 상황을 말하듯(예: 은행에서 보험료를 냈는데 영수증을 못 받았어요), "
        "숫자·기간=며칠/몇 %/몇 년 같은 숫자를 묻기, 조건·예외=어떤 경우 안 되는지/예외를 묻기, "
        "분류표=분류코드·지급률·해당 여부를 쉬운 말로 묻기(예: 배꼽 부위 탈장의 분류코드는?), 특약지정=특약 이름을 넣어 묻기\n"
        "- 질문 예시: " + " / ".join(STYLE) + "\n"
        f"출력은 JSON 배열만: [{{\"i\": 번호, \"ok\": true, \"question\": \"...\"}}] (총 {len(batch)}개)\n\n" + items)
    out = llm.ask(prompt, "claude-haiku-5-5")
    m = re.search(r"\[.*\]", out, re.S)
    if not m:
        raise RuntimeError(out[-500:])
    return {x["i"]: x["question"] for x in json.loads(m.group(0)) if x.get("ok", True)}


def main():
    rng = random.Random(SEED)
    evs = sample(section_lines(), rng)
    data = []
    for s in range(0, N, BATCH):
        batch = evs[s:s + BATCH]
        qs = ask(batch)
        for k, b in enumerate(batch):
            if k in qs:
                data.append({"id": f"e{len(data) + 1:03d}", "split": "dev" if len(data) % 2 == 0 else "test", "question": qs[k], **b})
        print(f"{len(data)}/{N}")
    json.dump(data, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
