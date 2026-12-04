# 보험 약관 RAG 대회 Run 기록

## 실행 방법
```
cd hi_2we_RAG
.venv\Scripts\python.exe contest\prep.py
.venv\Scripts\python.exe contest\run.py --name run14_front --dense BAAI/bge-m3 --bm25 --rider --rerank BAAI/bge-reranker-v2-m3 --n 30 --dedup --front --submit
```
- 환경: Python 3.11 venv, torch 2.14.1+cu126 (RTX 3050), kiwipiepy, rank_bm25, sentence-transformers
- 근거 자료: policy.pdf만 사용, 검색은 모두 코드가 자동 생성, 정답 하드코딩 없음
- 자체 평가셋: `make_eval.py`(v2, 190문항, dev/test), `make_eval_typed.py`(v3, p.57 유형 5종 140문항), 질문은 Claude haiku 헤드리스로 생성
- 채점: 대회 규칙과 같음 (NFKC, 글자·숫자만, bigram coverage ≥ 0.7, 특약 지정 질문은 그 특약만 정답)

## 자체 평가 (MRR@5 / Hit@1 / Hit@5)

| Run | 변경 | v1 (100) | v2 dev | v2 test | v3 유형별 |
|---|---|---|---|---|---|
| run01 | Baseline (쪽 단위 500/100, e5-small Vector) | 0.451 / 0.31 / 0.69 | 0.701 | 0.605 | 0.633 |
| run02 | 정제 + 섹션 연결 + 조항 단위 청킹(≤500, 150 겹침) + 특약명·조항 메타데이터 | 0.579 / 0.44 / 0.80 | | | |
| run03 | + BM25(Kiwi 형태소) RRF k=60 | 0.658 / 0.52 / 0.87 | | | |
| run04 | + 특약 지정 질문 필터 | 0.662 / 0.52 / 0.88 | | | |
| run05 | 임베딩 bge-m3 | 0.728 / 0.63 / 0.88 | | | |
| run06 | 임베딩 e5-large | 0.746 / 0.65 / 0.90 | | | |
| run07 | + bge-reranker-v2-m3 (후보 30) | 0.839 / 0.75 / 0.96 | | | |
| run08 | 후보 50 | 0.839 (변화 없음) | | | |
| run09 | + Top-5 중복 제거 | 0.847 / 0.75 / 0.97 | | | |
| run11 | bge-m3 + BM25 + 특약 + 리랭커 + 중복 제거 | 0.855 / 0.76 / 0.98 | 0.904 | 0.893 | 0.891 |
| run12 | 리랭커 한국어판(dragonkue) | | 0.899 | 0.879 | |
| run13 | 리랭커+1차 순위 앙상블 α=0.5 | | 0.858 | 0.904 | |
| — | 정제 보강: U+FFFD 깨짐 복구(194~196쪽), 특약 목차·간지·부표 안내 제거 | | 0.917* | 0.905* | 0.895* |
| run14 | + 앞쪽 요약 섹션(1~31쪽) 순위 뒤로 | | **0.937 / 0.90 / 0.99*** | **0.917 / 0.88 / 0.97*** | **0.909*** |

| l1 | run14 + LLM 리랭킹(claude-haiku-5-5, Top-10) | | 0.963 / 0.95 / 0.99* | 0.924 / 0.90 / 0.97* | 0.942* |
| alt1 | 문장 중심(줄·문장 단위 검색 → 근거 중심 500자 창) | | 0.941 / 0.91 / 0.98* | 0.911 / 0.84 / 0.99* | 0.931* |
| alt2 | alt1 + 청크 후보 합치기 | | 0.960 / 0.93 / 1.00* | 0.909 / 0.85 / 0.99* | 0.919* |
| **alt3** | **alt1 + LLM 리랭킹(haiku, Top-10)** | | 0.946 / 0.91 / 0.98* | **0.960 / 0.94 / 0.99*** | **0.950*** |

alt3 실행: `.venv\Scripts\python.exe contest\alt.py --name alt3_window_llm_submit --dense BAAI/bge-m3 --bm25 --rerank BAAI/bge-reranker-v2-m3 --rider --front --n 30 --llm 10 --workers 4 --submit`
LLM 리랭킹 결과는 `cache/llm_rerank.json`에 저장되어 같은 결과를 재현할 수 있음.

\* 평가셋에서 요약 섹션 출처 문항 제외(과제: "약관 본문"에서 근거 찾기)

## 리더보드 제출

| 제출 | 파일 | 자체 평가 | 리더보드 MRR@5 |
|---|---|---|---|
| Baseline | submission.json | v1 0.451 | 0.5321 (공개값) |
| 후보 A | submission_run14_front.json (LLM 없음, 완전 재현 가능) | v2 test 0.917 · v3 0.909 | **0.9840** / Hit@1 0.976 / Hit@5 0.992 |
| 1 | submission_alt3_window_llm_submit.json (문장 중심 + LLM, 요약 섹션 강등) | v2 test 0.960 · v3 0.950 | **0.8590** / Hit@1 0.852 / Hit@5 0.868 |
| 2 | submission_alt4_fix_llm.json (특약명 A10·Ⅱ 없이도 인식 + 요약 섹션 강등 해제) | — | **0.9630** / Hit@1 0.948 / Hit@5 0.980 |

| 3 | submission_alt5_rewrite_llm.json (2 + 질의 재작성(haiku) + 쪽 중간 바닥글 제거) | v4 0.935 (2번 방식 v4 0.919) | **0.9629** / Hit@1 0.940 / Hit@5 0.992 |
| 4 | submission_alt6_rewrite_psc3.json (3 + LLM 리랭킹 PSC 3회, Borda 합산, Anthropic API) | v4 0.946 / Hit@1 0.910 | **0.9723** / Hit@1 0.956 / Hit@5 0.992 |
| 5 후보 | submission_alt7_rewrite_psc3_high.json (4 + 리랭킹 haiku effort high, `RERANK_EFFORT=high`) | v4 0.949 / Hit@1 0.917 | **0.9840** / Hit@1 0.976 / Hit@5 0.992 |

| 6 | submission_alt8_high_judge_opus.json (5 + Top-3 순서만 claude-opus-5-5가 다시 정함, `--judge claude-opus-5-5`) | v4 0.956 / Hit@1 0.931 | **0.9780** / Hit@1 0.964 / Hit@5 0.992 |
| 7 | submission_alt9_high_llm20_opus.json (6 + LLM 리랭킹 후보 10→20개, `--llm 20`) | v4 0.959 / Hit@1 0.931 / Hit@5 0.993 | **0.9840** / Hit@1 0.976 / Hit@5 0.992 |

v4에서 효과 없던 시도: Contextual Retrieval(문맥 3,353개, 0.937), PSC 5회(0.942), 1·2위 근거를 한 창에 합치기(pack, 0.937: 원래 1위 내용이 잘림).
Top-3 재판정: 4차 방식 위에서 opus·sonnet 모두 0.946 → 0.953(같은 폭), effort high 위에서 opus 0.956. opus 판정 Top-5(0.950)·opus PSC 3회(0.949)는 Top-3 1회(0.956)보다 낮음.
v4 실패 분석(`diag_alt.py --full`, 13문항): 같은 조항의 옆 문단 선택 6, 같은 문장이 다른 곳(표28 vs 정의 조항 등)에 있음 4, Top-5 밖 2.

2 vs 3 토론 결과: 같은 입력으로 LLM 리랭킹을 다시 호출하면 v4에서 1위가 15~17% 바뀌고 MRR이 ±0.01 흔들림 → 2와 3의 차이(2~3문항)는 잡음 범위. PSC(순서를 섞어 3번 정렬 후 합산)가 잡음을 줄이며 A·B 모두 +0.01~0.02.

v4 평가셋(make_eval_v4.py, 144문항): 접미사 없는 특약명·복합 질문·요약서 문항을 넣어 실제 질문에 맞춤. 리더보드 1→2 변화를 같은 방향으로 재현함.

제출 1→2 분석: Hit@1≈Hit@5였던 제출 1은 순위가 아니라 "Top-5에 정답이 아예 없음"(13%)이 원인이었다.
실제 질문은 특약명을 "보철치료보장특약"처럼 접미사 없이 부르고(특약 필터 미작동 → 다른 특약 조항이 오답), 요약서·가이드북에만 있는 내용도 묻는다.
자체 평가셋은 정식 특약명을 쓰게 생성했고 요약 섹션 문항을 제외해서 두 문제를 측정하지 못했다.
