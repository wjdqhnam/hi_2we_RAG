import json
import os
import random
import sys

import make_eval
from prep import DIR, section_lines

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.join(DIR, "eval_v4.json")
N = 150
SEED = 23
TYPES = ["일상표현", "숫자·기간", "조건·예외", "분류표", "특약지정"]

# 실제 대회 질문의 특징(접미사 없는 특약명, 여러 부분을 묻는 질문, 요약서·표 질문)을 반영한 지시
EXTRA = ("- 특약 이름은 실제 고객처럼 접미사를 빼고 쓴다: 'A10', 'Ⅱ', '(무배당, 갱신형)'은 넣지 않는다 "
         "(예: 보철치료보장특약, 보험금 대리청구 지정서비스특약)\n"
         "- 3개 중 1개 정도는 두 가지를 함께 묻는다 (예: 각각 몇 개이고, 그 이후는 어떻게 되나요?)\n"
         "- 근거가 요약표·안내문이면 '표에서', '안내된'처럼 그 자료를 가리키는 말을 써도 된다\n")


def main():
    make_eval.N = N
    rng = random.Random(SEED)
    evs = make_eval.sample(section_lines(), rng)
    for b in evs:
        b["type"] = "특약지정" if b["name_rider"] else rng.choice(TYPES[:4])
    data = []
    for s in range(0, N, 10):
        batch = evs[s:s + 10]
        qs = make_eval.ask(batch, EXTRA)
        for k, b in enumerate(batch):
            if k in qs:
                data.append({"id": f"v{len(data) + 1:03d}", "split": "test", "question": qs[k], **b})
        print(f"{len(data)}/{N}", flush=True)
    json.dump(data, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
