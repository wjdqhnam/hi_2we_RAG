import os

import anthropic

DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = "claude-haiku-5-5"


# contest/.env 의 KEY=VALUE 줄을 환경변수로 읽는다 (이미 설정된 값은 덮지 않음)
def _load_env():
    path = os.path.join(DIR, ".env")
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        k, sep, v = line.strip().partition("=")
        if sep and k and not k.startswith("#") and v:
            os.environ.setdefault(k.strip(), v.strip())


_load_env()
_client = None


def ask(prompt, model=MODEL, max_tokens=16000, doc=None, effort=None):
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=5)
    content = prompt
    if doc:
        # 같은 문서로 여러 번 묻는 호출은 문서 부분을 캐시해 다시 읽는 비용을 줄인다
        content = [{"type": "text", "text": f"<document>\n{doc}\n</document>", "cache_control": {"type": "ephemeral"}},
                   {"type": "text", "text": prompt}]
    extra = {"output_config": {"effort": effort or "low"}} if doc or effort else {}
    r = _client.messages.create(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": content}], **extra)
    # 거절·빈 응답이면 빈 문자열을 돌려주고, 호출한 쪽이 원래 순서로 대체한다
    if r.stop_reason == "refusal":
        return ""
    return "".join(b.text for b in r.content if b.type == "text")
