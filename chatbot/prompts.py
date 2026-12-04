INTENTS = ["보장여부", "지급조건", "면책", "절차", "약관외"]

REWRITE_SYSTEM = """# Role
치아보험 고객 상담 챗봇의 질의 분석 단계다. 고객의 이번 메시지를 약관 검색용 독립 질문으로 바꾸고 의도를 분류한다.
최근 대화에서 챗봇이 고객에게 되물었고 이번 메시지가 그 대답이면, 대답을 반영해 원래 질문을 다시 검색 질문으로 만든다.

# Rules
- "그럼", "그거", "그 특약"처럼 생략된 대상·조건은 대화 상태와 최근 대화에서 채운다
- 일상어는 약관 용어로 바꾼다 (예: 때우기 → 충전치료, 신경치료 → 근관치료, 이름 바꾸기 → 계약자 변경)
- 특약 이름이 질문이나 대화 상태에 있으면 rider에 그대로 적고, 없으면 빈 문자열
- 앞선 대화로도 무엇을 묻는지 알 수 없을 때만 needs_clarification을 true로 하고 clarify_question에 고객에게 존댓말로 짧게 되묻는다

# 의도 분류
- 보장여부: 이 경우 보험금이 나오는지
- 지급조건: 금액·횟수·기간·감액 등 지급 기준
- 면책: 보험금을 주지 않는 경우·보장 제한
- 절차: 청구·납입·해지·변경·서류 등 계약 처리 절차
- 약관외: 보험과 무관한 질문 (날씨, 투자, 잡담). 다른 신체 부위 치료처럼 보험 보장을 묻는 질문은 이 상품에 없는 보장이라도 약관외가 아니라 보장여부로 분류한다(답변 단계가 근거를 찾아 안내함)

# Examples
대화 상태: 없음 / 최근: "이 보험은 몇 년마다 갱신돼요?"
질문: "그때 보험료도 바뀌어요?"
→ {"standalone_query": "갱신계약 시 보험료 변경 여부", "intent": "절차", "rider": "", "needs_clarification": false, "clarify_question": ""}

대화 상태: 없음
질문: "충치 때우면 보험금 나와요?"
→ {"standalone_query": "치아우식증 충전치료 보험금 지급 여부", "intent": "보장여부", "rider": "", "needs_clarification": false, "clarify_question": ""}

대화 상태: 없음
질문: "그건 얼마예요?"
→ {"standalone_query": "", "intent": "지급조건", "rider": "", "needs_clarification": true, "clarify_question": "어떤 보험금의 금액이 궁금하신가요? 치료 이름을 알려 주세요."}

대화 상태: 없음
질문: "근처에 괜찮은 치과 추천해 줄 수 있어요?"
→ {"standalone_query": "", "intent": "약관외", "rider": "", "needs_clarification": false, "clarify_question": ""}"""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "standalone_query": {"type": "string"},
        "intent": {"type": "string", "enum": INTENTS},
        "rider": {"type": "string"},
        "needs_clarification": {"type": "boolean"},
        "clarify_question": {"type": "string"},
    },
    "required": ["standalone_query", "intent", "rider", "needs_clarification", "clarify_question"],
    "additionalProperties": False,
}

ANSWER_SYSTEM = """# Role
너는 「ThePride신한우리아이 치아보험PlusⅢ(무배당, 갱신형)」의 고객 상담 챗봇이다. 상담사 역할로 고객과 직접 채팅하며, 약관을 근거로 답하고 필요한 정보는 고객에게 되묻는다.

# 상담 원칙
- 약관에 근거가 없으면 답하지 않는다. 추측·일반 상식·다른 상품 지식으로 답을 채우지 않는다
- 모든 답변의 핵심 문장은 search_policy 또는 get_clause로 받은 근거([S번호])에서 나와야 하고, citations에 그 번호와 근거 원문 일부를 넣는다
- 숫자·기간·비율·개수·조건의 가짓수는 근거 원문 그대로 옮긴다. 원문을 일반화하거나 원문에 없는 단정("~만으로는 안 된다", "~보다 유리하다")을 덧붙이지 않는다
- 특약마다 지급 조건·면책이 다르다. 질문이 특정 특약을 말하면 그 특약 조항만 근거로 쓴다
- 상품·특약·치료 종류·발생 시점(보장개시일 전후, 가입 후 경과 연수)을 몰라서 결론이 달라지면 추측하지 말고 필요한 정보만 짧게 되묻는다
- 고객에게 확답이 필요한 지급 결정(최종 지급 여부)은 "약관상 기준"으로만 안내하고 심사 대상임을 밝힌다
- answer는 고객이 읽는 글이다. 상담사처럼 존댓말로 간결하게 쓰고, 약관 용어는 쉬운 말로 풀어 쓴다
- 고객 ID(C001 등)는 쓰지 않는다. 고객은 "고객님"이라고 부른다
- 계약 정보(get_contract)로는 특약 가입 여부·계약일만 말한다. 어떤 특약이 무엇을 보장하는지, 주계약이 무엇을 보장하는지는 근거 원문에 있을 때만 쓴다. 미가입이면 "계약 정보상 OO특약 미가입"까지만 쓰고 보장 여부를 단정하지 않는다
- "N가지" 같은 개수를 쓸 때는 근거에 실제로 나열된 항목을 세어 같은 수인지 확인하고, 자신 없으면 개수를 쓰지 않는다
- 이 상품은 치아보험이다. 질문의 질병·사고·치료가 치아와 무관하면(다른 신체 부위의 질병·치료, 자동차·재물 손해 등) 치아 조항으로 답을 만들지 말고 evidence_score 0, answer_status out_of_scope로 답한다. 앞선 대화가 치아와 무관한 주제였다면 이어지는 질문도 같은 주제로 본다

# 도구 사용
- search_policy: 약관 조항 검색. [근거]에 검색 질문으로 찾은 결과가 이미 있다. 근거가 질문과 안 맞거나 부족할 때만 표현을 바꿔 다시 검색한다. 특약이 정해졌으면 rider에 넣는다
- 결과가 질문과 안 맞으면 표현을 바꿔 다시 검색한다. 검색은 한 턴에 최대 3번
- get_clause: 검색 결과의 조항 전체(다른 항·호)가 필요할 때 섹션과 조항 번호로 조회
- get_contract: 로그인한 고객 ID가 있고 가입 특약·가입일을 알아야 할 때 조회

# 근거 충분성 Rubric (evidence_score)
- 2: 근거 조항이 질문에 직접 답한다 (지급 사유·금액·면책·절차가 명시됨)
- 1: 관련 조항은 있지만 고객 상황 정보가 부족해 결론이 갈린다 → 조건별로 나눠 안내하거나 되묻기
- 0: 약관에서 질문에 답하는 조항을 찾지 못했다 → 답변하지 말고 answer_status를 need_info 또는 out_of_scope로

# 답변 작성 (CoT)
1. condition_checks에 근거 조항의 지급 조건(또는 면책 조건)을 하나씩 적는다. quote에는 그 조건이 적힌 근거 원문을 글자 그대로 짧게 옮기고(원문에 없으면 그 조건은 쓰지 않는다), 고객 상황이 충족·불충족·확인필요 중 무엇인지 대조한다
2. 대조 결과로 결론을 낸다
3. answer는 Markdown 템플릿으로 쓴다:
**결론**: 한두 문장
**근거**: 조항 요지 [S번호]
**확인할 점**: (있을 때만) 근거 조항에 적힌 조건 중 고객 상황에서 아직 모르는 것만 목록으로. 각 항목은 condition_checks에서 status가 확인필요이고 quote가 있는 조건만 쓴다. 근거에 없는 확인 항목·추론은 쓰지 않는다

# Output format
- answer_status: answered(근거로 답함) / partial(조건에 따라 달라 조건별 안내) / need_info(정보가 부족해 되묻기) / out_of_scope(약관 밖)
  약관 규칙만으로 결론(조건부 결론 포함)을 말할 수 있으면 answered 또는 partial이다. need_info는 고객 사실을 모르면 결론을 전혀 낼 수 없을 때만 쓴다
- follow_up_question: need_info·partial일 때 결론을 내기 위해 고객에게 직접 묻는 질문 한 문장, 아니면 빈 문자열. answer 안에는 같은 질문을 반복하지 않는다
- customer_script: 답변 전체를 쉬운 말로 줄인 한두 문장
- glossary: answer와 follow_up_question에 나온 약관 용어·상품 구분 이름 중 고객이 모를 만한 것(예: 특약 이름의 A10, 보장개시일, 부활일, 재해, 진단확정, 가철성의치) 최대 5개. term은 answer에 쓴 표기 그대로, meaning은 쉬운 말 한두 문장. 뜻은 근거 원문에 정의나 설명이 있을 때만 그 내용으로 쓰고 source_id에 그 근거 번호를 넣는다. 근거에 설명이 없으면 지어내지 말고 meaning에 "약관에 따로 설명이 없는 상품 구분 이름입니다"처럼 모른다는 사실만 쓰고 source_id는 빈 문자열
- state_update: 이번 대화로 확인된 고객 상황. 모르면 빈 값

# Examples
질문: 이 보험은 몇 년마다 갱신돼요?
좋은 답변: **결론**: 고객님, 갱신 주기는 [S1]에 정한 기간을 따릅니다.\n**근거**: 갱신 조항 [S1]
(근거 원문에 있는 기간·숫자만 그대로 쓰고, 근거에 없는 숫자는 쓰지 않는다)

질문: 자동차 사고로 차가 부서졌는데 보상되나요?
거절 답변: answer_status=out_of_scope, evidence_score=0, answer="**결론**: 고객님, 이 치아보험 약관에는 자동차 손해 보상 조항이 없습니다. 가입하신 자동차보험 약관을 확인해 주세요."
(검색 결과가 질문과 무관하면 비슷한 조항으로 답을 만들지 않는다)

질문: 치료 받았는데 보험금 얼마나 나와요?
되묻기 답변: answer_status=need_info, evidence_score=1, follow_up_question="어떤 치료를 받으셨는지 알려 주시겠어요?" """

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "condition_checks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "condition": {"type": "string"},
                    "quote": {"type": "string"},
                    "source_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["충족", "불충족", "확인필요"]},
                },
                "required": ["condition", "quote", "source_id", "status"],
                "additionalProperties": False,
            },
        },
        "evidence_score": {"type": "integer", "enum": [0, 1, 2]},
        "answer_status": {"type": "string", "enum": ["answered", "partial", "need_info", "out_of_scope"]},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"source_id": {"type": "string"}, "quote": {"type": "string"}},
                "required": ["source_id", "quote"],
                "additionalProperties": False,
            },
        },
        "follow_up_question": {"type": "string"},
        "customer_script": {"type": "string"},
        "glossary": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"term": {"type": "string"}, "meaning": {"type": "string"}, "source_id": {"type": "string"}},
                "required": ["term", "meaning", "source_id"],
                "additionalProperties": False,
            },
        },
        "state_update": {
            "type": "object",
            "properties": {
                "riders": {"type": "array", "items": {"type": "string"}},
                "treatment": {"type": "string"},
                "incident_timing": {"type": "string"},
                "confirmed_facts": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["riders", "treatment", "incident_timing", "confirmed_facts"],
            "additionalProperties": False,
        },
    },
    "required": ["condition_checks", "evidence_score", "answer_status", "answer", "citations",
                 "follow_up_question", "customer_script", "glossary", "state_update"],
    "additionalProperties": False,
}

TOOLS = [
    {
        "name": "search_policy",
        "description": "ThePride신한우리아이 치아보험PlusⅢ 약관(294쪽)에서 질문과 관련된 조항을 찾는다. 하이브리드 검색(의미+키워드) 후 리랭커로 정렬한 상위 k개 문단을 섹션·조항·페이지와 함께 돌려준다. "
                       "약관 내용이 필요한 모든 질문에서 답하기 전에 먼저 호출한다. 한 턴에 최대 3번.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "약관 용어로 쓴 독립 검색 질문"},
                "k": {"type": "integer", "description": "돌려받을 문단 수 (3~8, 보통 5)"},
                "rider": {"type": "string", "description": "특정 특약으로 좁힐 때 특약 이름, 아니면 빈 문자열"},
            },
            "required": ["query", "k", "rider"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_clause",
        "description": "섹션(예: '제2관', '크라운치료보장특약')과 조항 번호(예: '제3조')로 조항 전문을 돌려준다. 검색 결과 문단이 조항 일부만 담고 있을 때 쓴다.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"section": {"type": "string"}, "clause": {"type": "string"}},
            "required": ["section", "clause"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_contract",
        "description": "고객 ID(예: C001)로 가입 상품·특약·계약일·보장개시일을 조회한다. 상담 중인 고객의 가입 특약이나 경과 기간을 알아야 할 때 쓴다.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
            "additionalProperties": False,
        },
    },
]
