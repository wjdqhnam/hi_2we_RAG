# 보험 상담사용 멀티턴 RAG 챗봇

「ThePride신한우리아이 치아보험PlusⅢ(무배당, 갱신형)」 약관(policy.pdf, 294쪽)을 근거로, 챗봇이 상담사 역할을 맡아 고객과 직접 채팅하는 웹 서비스.
고객 질문에 약관 근거(조항·페이지)로 답하고, 결론이 고객 상황에 따라 갈리면 고객에게 되물은 뒤 대답을 반영해 다시 안내한다.
(처음에는 상담사가 묻는 보조 도구로 만들었으나, 화면 사용성 검토 후 2026-12-04 고객 응대형으로 바꿨다. 아래 평가 v1~v7은 상담사용 질문 문구로 잰 결과다.)
2주차 대회에서 만든 검색 시스템(리더보드 MRR@5 0.9840)을 `search_policy` 도구로 연결했다.

## 실행 방법
```
cd hi_2we_RAG
# contest\.env 에 ANTHROPIC_API_KEY=... (대회 때 만든 파일을 그대로 사용)
.venv\Scripts\python.exe -m uvicorn server:app --app-dir chatbot --port 8000
```
- 브라우저에서 http://localhost:8000 → 상담 고객(선택) → 질문 입력
- 서버 시작 시 임베딩·리랭커를 GPU에 한 번 올린다(약 45초, VRAM 약 2.5GB)
- 평가: `.venv\Scripts\python.exe chatbot\eval_chat.py --ver v6 --note "변경 내용"` → `chatbot/eval/history.jsonl`·`history.csv`, `results_v6.jsonl`
- 단독 확인: `python chatbot\search.py`(검색 자체 점검), `python chatbot\bot.py`(3턴 대화 자체 점검)

## 구조
```
브라우저 static/index.html ── POST /api/chat ──> server.py (세션별 대화 상태, 턴 기록 logs/*.jsonl)
                                                    │
                                                 bot.py  한 턴 = 8단계
   ① 입력: 질문 + 대화 상태 요약 + 최근 3턴 + 고객 ID           (Context Engineering)
   ② ③ analyze(): 독립 검색 질문 재작성 + 의도 분류 (haiku)     (Prompt Chaining, Few-shot, Structured Outputs)
        └ 약관외 → 바로 안내 / 대상 불명 → 바로 되묻기
   ④ answer(): 재작성 질문으로 search_policy를 코드가 먼저 실행해 근거를 질문 앞에 넣고, haiku가 필요하면 search_policy·get_clause·get_contract를 더 호출 (Function calling, 한 턴 검색 최대 3회)
   ⑤ 근거 충분성 0·1·2 판정                                      (Rubric)
   ⑥ 조건 대조(condition_checks) 후 결론, Markdown 템플릿 답변     (CoT)
   ⑦ JSON Schema 출력: 답변·인용·answer_status·되묻기·안내 멘트·state_update (Structured Outputs)
   guard(): 받은 적 없는 근거 번호 인용 삭제, 근거 없는 "답변"은 보류로 바꿈
   ⑧ 화면: 답변 + 근거 원문 패널(인용 조항 강조, 인용 구절 하이라이트)
                                                    │
                                     search.py  Searcher (대회 코드 contest/alt.py·run.py 재사용)
   bge-m3 Dense + Kiwi BM25 → RRF → 특약 필터 → 문장 중심 500자 창 → bge-reranker-v2-m3 → 중복 제거 → Top-k
```

| 파일 | 역할 |
|---|---|
| `search.py` | 대회 검색 파이프라인을 모델 상주형 클래스로 감쌈. 결과에 섹션·조항·페이지(쪽 번호) 포함 |
| `prompts.py` | 시스템 프롬프트 2개, JSON Schema 2개, 도구 정의 3개 |
| `bot.py` | 턴 처리(재작성 → 도구 호출 답변 → 검증 → 상태 갱신) |
| `server.py` | FastAPI, 세션·로그 |
| `contracts.json` | `get_contract`용 가상 고객 3명(실제 고객 아님) |
| `eval_chat.py` | 멀티턴 시나리오 12개×3턴 자동 평가 |

## 사용 모델
| 단계 | 모델 | 설정 |
|---|---|---|
| 질의 재작성·의도 분류 | `claude-haiku-5-5` | effort low, JSON Schema 출력 |
| 도구 호출·답변 | `claude-haiku-5-5` | effort medium, JSON Schema 출력 + strict 도구. 비교 평가 때만 `CHAT_MODEL` 환경변수로 다른 모델 사용 |
| 평가 채점 | `claude-sonnet-5-5` | effort low, JSON Schema 출력 |
| 검색 | BAAI/bge-m3, BAAI/bge-reranker-v2-m3, kiwipiepy | 대회 설정 그대로 (LLM 리랭킹은 답변 모델이 직접 읽으므로 생략) |

## 프롬프트 (prompts.py)
- System·User 분리: 상담 원칙·금지 사항·Rubric·Few-shot은 system(고정, prefix cache), 질문·대화 상태·최근 대화·질의 분석은 user
- Markdown 템플릿: `# 대화 상태` · `# 최근 대화` · `# 이번 질문 분석` · `# 질문` 순서, 근거(도구 결과)는 질문 뒤에 붙어 질문 가까이 위치
- Few-shot: 재작성(생략 채우기·일상어→약관 용어·되묻기·약관외), 답변(좋은 답변·거절 답변·되묻기 답변)
- 핵심 원칙: 약관에 근거가 없으면 답하지 않는다 / 모든 핵심 문장에 [S번호] 인용 / 특약 지정 시 그 특약 조항만
- Prefix cache: tools → system 순서가 고정이라 2번째 호출부터 캐시 읽기. 턴 기록의 `usage.cache_read`로 확인

## 평가·개선
- `eval/history.csv`(버전별 요약), `eval/results_<ver>.jsonl`(턴별 결과·채점 코멘트), `.venv\Scripts\python.exe chatbot\eval\export_report.py`로 보고서 데이터 생성
- 평가는 시나리오 6개씩 병렬 실행(`--workers 6`), 턴마다 저장되어 끊기면 같은 명령으로 이어서 실행

| 버전 | 바꾼 것 | 통과율 |
|---|---|---|
| v1b | 기준선(haiku, 채점 수정) | 41.7% |
| v2 | 첫 검색을 코드가 실행, 근거를 질문 앞에 | 52.8% |
| v3 | 본문 [S번호] 인용 보정, 치아 무관 질문은 약관 밖 | 55.6% |
| v4 | 근거 원문 그대로 옮기기, 조건 대조에 원문 quote | 66.7% |
| v5 | 보험 보장 질문은 답변 단계에서 근거와 함께 안내 | 66.7% |
| v6 | 약관 밖 고정 답변, 고객 ID 미노출, 계약 정보로 보장 단정 금지 | 55.6% (고정 문구 반복으로 하락) |
| v7 | 약관 밖 고정 답변에 질문 내용 포함 (상담사용 마지막) | 72.2% (홀드아웃 83.3%, 인용 100%) |
| v8 | 고객 응대형 전환 + 용어 풀이 + Few-shot 예시를 평가 문항과 겹치지 않게 교체, 시나리오 고객 말투 (최종) | 69.4% (개선용 62.5%, 홀드아웃 83.3%, 근거 일치 0.903) |

v7까지는 Few-shot 예시 일부가 개선용 평가 문항과 같거나 비슷했다(예: "그럼 1년에 몇 개까지 돼요?", "그거 돼요?", 골절 입원비). v8에서 예시를 평가에 없는 상황으로 바꿨으므로, 개선용 점수 하락분은 예시와 겹쳐 생긴 이득이 빠진 것으로 본다. 홀드아웃 4개 시나리오는 처음부터 예시와 겹치지 않았다.
| v3-opus | v3에서 답변 모델만 opus (33턴) | 72.7% vs haiku 57.6%, 비용 35배, p90 26초 |
