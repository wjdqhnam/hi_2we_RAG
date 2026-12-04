import json
import os
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from bot import CONTRACTS, DIR, Bot, new_session

app = FastAPI()
app.mount("/static", StaticFiles(directory=os.path.join(DIR, "static")), name="static")
bot = Bot()
sessions = {}
LOGS = os.path.join(DIR, "logs")
os.makedirs(LOGS, exist_ok=True)


class ChatIn(BaseModel):
    session_id: str = Field(pattern=r"^[0-9a-f]{1,32}$")
    question: str = Field(min_length=1, max_length=1000)
    customer_id: str = Field(default="", max_length=16)


@app.get("/")
def index():
    return FileResponse(os.path.join(DIR, "static", "index.html"))


@app.get("/api/customers")
def customers():
    return [{"id": k, **{f: v[f] for f in ("name", "riders", "contract_date", "coverage_start", "premium_status")}} for k, v in CONTRACTS.items() if not k.startswith("_")]


@app.post("/api/session")
def create_session():
    return {"session_id": uuid.uuid4().hex[:12]}


@app.post("/api/chat")
def chat(body: ChatIn):
    sess = sessions.setdefault(body.session_id, new_session(body.customer_id))
    if body.customer_id and body.customer_id not in CONTRACTS:
        raise HTTPException(400, "알 수 없는 고객 ID")
    sess["customer_id"] = body.customer_id
    rec = bot.turn(sess, body.question.strip())
    # 정성 평가·개선 히스토리용으로 턴마다 기록을 남긴다
    with open(os.path.join(LOGS, f"{body.session_id}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {**rec, "state": sess["state"]}
