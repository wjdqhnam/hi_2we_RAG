# hi_2we_RAG · 치아보험 약관 RAG 검색 + 상담 챗봇

치아보험 약관(PDF 294쪽)을 근거로 답하는 RAG 프로젝트입니다. 두 부분으로 되어 있습니다.

1. **약관 RAG 검색 대회** (`contest/`): 질문마다 근거가 되는 약관 문단을 찾아 1위에 올리는 검색 시스템. 리더보드 **MRR@5 0.5321(베이스라인) → 0.9840**
2. **상담 챗봇** (`chatbot/`): 위 검색 시스템을 도구로 연결한 멀티턴 웹 챗봇. 약관 조항·쪽 번호를 인용해 답하고, 근거가 없으면 답을 보류하거나 고객에게 되묻습니다. 자체 평가 홀드아웃 통과율 **83.3%**

## 구조

```
hi_2we_RAG/
├─ requirements.txt
├─ contest/                     약관 검색 (대회)
│  ├─ .env.example              API 키 설정 예시 (.env로 복사해 사용)
│  ├─ baseline.py               대회 베이스라인 + 약관 PDF·질문 템플릿 자동 다운로드
│  ├─ prep.py                   PDF 파싱 → 정제 → 조항 단위 청킹 → chunks.json
│  ├─ run.py                    하이브리드 검색(bge-m3 + BM25 → RRF) · 특약 필터 · 리랭커
│  ├─ alt.py                    문장 중심 창 · 질의 재작성 · LLM 리랭킹(PSC) · 제출 파일 생성
│  ├─ llm.py                    Claude API 호출 (.env 또는 환경변수에서 키를 읽음)
│  ├─ make_eval*.py             자체 평가셋 생성
│  ├─ diag*.py, show.py, merge.py  실패 분석·점검 도구
│  ├─ RUNS.md, runs.jsonl       실험·제출 기록
│  └─ README.md                 베이스라인 설명
└─ chatbot/                     상담 챗봇
   ├─ server.py                 FastAPI 서버 (세션·대화 로그)
   ├─ bot.py                    한 턴 처리: 질의 분석 → 약관 검색·답변(도구 호출) → 인용 검증(guard)
   ├─ prompts.py                시스템 프롬프트, JSON Schema, 도구 정의
   ├─ search.py                 대회 검색 파이프라인을 챗봇용으로 감싼 클래스
   ├─ contracts.json            테스트용 가상 고객 계약 (실제 고객 아님)
   ├─ eval_chat.py              멀티턴 시나리오 자동 평가 (LLM-as-a-Judge)
   ├─ eval/history.csv          버전별 평가 요약
   ├─ static/                   웹 화면
   └─ README.md                 챗봇 상세 설명 (구조·프롬프트·평가 기록)
```

## 검색 파이프라인

```
약관 PDF → 정제(머리글·목차 제거, 깨진 글자 복구) → 조항 단위 청킹 + 메타데이터(특약·조항·쪽)
→ [넓게] 질의 재작성(haiku) → bge-m3 + BM25(Kiwi) → RRF → 특약 필터 → 후보 30개
→ [좁게] bge-reranker-v2-m3 (Cross-encoder) 재채점
→ [판단] haiku가 상위 후보를 읽고 순위 결정, 순서를 섞어 3번 묻고 합산(PSC)
→ Top-5 제출
```

| 단계 | 효과 (자체 평가 MRR@5) |
|---|---|
| 조항 단위 청킹 | +0.128 |
| BM25 하이브리드 / bge-m3 | +0.079 / +0.066 |
| 리랭커 | +0.093 (단일 기법 최대) |
| 실패 분석(특약명 인식·요약서 포함) | 리더보드 0.859 → 0.963 |

자세한 실험 기록은 [`contest/RUNS.md`](contest/RUNS.md), 챗봇 구조와 평가는 [`chatbot/README.md`](chatbot/README.md)에 있습니다.

## 실행 방법

### 1. 설치 (Python 3.11)

```powershell
git clone https://github.com/wjdqhnam/hi_2we_RAG.git
cd hi_2we_RAG
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

GPU가 있으면 CUDA용 torch를 설치하면 임베딩·리랭커가 빨라집니다. 처음 실행할 때 임베딩·리랭커 모델을 Hugging Face에서 내려받습니다.

### 2. API 키 설정

키는 코드나 Git에 넣지 않고 **환경변수**로 관리합니다. 둘 중 하나를 쓰면 됩니다.

```powershell
# 방법 A: 환경변수
$env:ANTHROPIC_API_KEY = "발급받은 키"

# 방법 B: .env 파일 (Git에 올라가지 않음)
copy contest\.env.example contest\.env   # 그 뒤 contest\.env 에 키 입력
```

### 3. 약관 데이터 준비

대회 원본 데이터(약관 PDF, 질문 템플릿)는 이 레포에 포함하지 않습니다. 아래 명령이 대회 사이트(https://rag-contest.asmr-cove.workers.dev)에서 자동으로 내려받고, 청크 파일을 만듭니다.

```powershell
.venv\Scripts\python.exe contest\baseline.py   # policy.pdf, submission_template.json 다운로드 + 베이스라인 제출 파일
.venv\Scripts\python.exe contest\prep.py       # 파싱·정제·조항 단위 청킹 → contest\chunks.json
```

### 4. 검색 제출 파일 만들기 (최종 설정 예시)

```powershell
$env:RERANK_EFFORT = "high"
.venv\Scripts\python.exe contest\alt.py --name final --dense BAAI/bge-m3 --bm25 --rerank BAAI/bge-reranker-v2-m3 --rider --n 30 --llm 10 --rewrite --psc 3 --skip_eval --submit
```

- `--skip_eval`: 자체 평가셋 없이 제출 파일만 만듭니다. 평가셋은 `contest\make_eval_v4.py`로 만들 수 있습니다(Claude API 사용).
- LLM 호출 결과는 `contest\cache\`에 저장되어 다시 실행할 때 재사용됩니다.

### 5. 챗봇 실행

```powershell
.venv\Scripts\python.exe -m uvicorn server:app --app-dir chatbot --port 8000
```

브라우저에서 http://localhost:8000 을 엽니다. 서버 시작 때 임베딩·리랭커를 한 번 올리므로 약 1분 걸립니다(GPU 기준 VRAM 약 2.5GB).

```powershell
# 챗봇 자동 평가 (36턴, sonnet 채점, Claude API 사용)
.venv\Scripts\python.exe chatbot\eval_chat.py --ver test --note "설명"
```

## 사용 모델

| 용도 | 모델 |
|---|---|
| 임베딩 | BAAI/bge-m3 |
| 리랭커 | BAAI/bge-reranker-v2-m3 |
| 형태소 분석(BM25) | kiwipiepy |
| 질의 재작성·LLM 리랭킹·챗봇 답변 | claude-haiku-5-5 |
| 챗봇 평가 채점 | claude-sonnet-5-5 |

## 레포에 올리지 않은 것

- `.env` (API 키): `.env.example`만 포함
- 대회 원본 데이터와 파생 파일: 약관 PDF, 질문 템플릿, 청크·페이지 JSON, 평가셋, 제출 파일
- 임베딩 캐시, 벡터 DB, 챗봇 대화 로그, 약관 원문이 인용된 턴별 평가 결과

`chatbot/contracts.json`의 고객 정보는 테스트용 가상 데이터입니다.
