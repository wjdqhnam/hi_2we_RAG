import json
import os
import random
import re
import sys

from make_eval import ask, is_rider
from prep import DIR, section_lines

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.join(DIR, "eval_typed.json")
PER_TYPE = 30
SEED = 11
# p.57 질문 유형별로 근거를 뽑는 조건
TYPES = {
    "일상표현": lambda s, l: True,
    "숫자·기간": lambda s, l: re.search(r"\d+\s*(일|년|개월|%|회|세|만원|시간)", l),
    "조건·예외": lambda s, l: re.search(r"다만|제외|않습니다|아니한", l),
    "분류표": lambda s, l: ("분류표" in s or "부표" in s) and re.search(r"[A-Z]\d{2}|\||지급률|\d+\)", l),
    "특약지정": lambda s, l: is_rider(s),
}


def evidence(line, rng):
    if len(line) <= 300:
        return line
    sents = re.split(r"(?<=다\.)\s+", line)
    ev = ""
    for x in sents[rng.randrange(len(sents)):]:
        if len(ev) + len(x) > 300:
            break
        ev = f"{ev} {x}".strip()
    return ev


def main():
    rng = random.Random(SEED)
    by_sec = section_lines()
    lines = [(s, no, l) for s, items in by_sec.items() for no, l in items]
    data, used = [], set()
    for t, cond in TYPES.items():
        pool = [x for x in lines if cond(x[0], x[2])]
        picked = []
        while len(picked) < PER_TYPE:
            s, no, l = rng.choice(pool)
            ev = evidence(l, rng)
            if not (50 <= len(ev) <= 300) or ev in used or not re.search(r"[가-힣]{6}", ev):
                continue
            used.add(ev)
            picked.append({"section": s, "page": no, "evidence": ev, "type": t, "name_rider": t == "특약지정"})
        for k in range(0, PER_TYPE, 10):
            batch = picked[k:k + 10]
            qs = ask(batch)
            for j, b in enumerate(batch):
                if j in qs:
                    data.append({"id": f"t{len(data) + 1:03d}", "split": "test", "question": qs[j], **b})
        print(t, len(data), flush=True)
    json.dump(data, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
