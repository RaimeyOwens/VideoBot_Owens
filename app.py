from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime

import os
import uuid
import uvicorn
import json

load_dotenv()

app = FastAPI(title="VideoVolleybot")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

UPLOAD_DIR = "uploads"
DATA_DIR = "data"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

HISTORY_FILE = os.path.join(DATA_DIR, "feedback_history.json")

if not os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "w") as f:
        json.dump([], f)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def save_feedback(video_id, feedback_data):
    try:
        with open(HISTORY_FILE, "r") as f:
            history = json.load(f)
    except Exception:
        history = []

    history.append({
        "timestamp": datetime.now().isoformat(),
        "video_id": video_id,
        "feedback": feedback_data
    })

    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


@app.get("/")
def home():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    video_id = str(uuid.uuid4())
    ext = file.filename.split(".")[-1]
    filename = f"{video_id}.{ext}"
    path = os.path.join(UPLOAD_DIR, filename)

    with open(path, "wb") as buffer:
        buffer.write(await file.read())

    return {
        "video_id": video_id,
        "filename": filename
    }


class ChatRequest(BaseModel):
    message: str
    video_id: str | None = None


@app.post("/chat")
def chat(req: ChatRequest):
    message_lower = req.message.lower()

    analysis_keywords = [
        "analyze",
        "analysis",
        "evaluate",
        "score",
        "review",
        "view",
        "look at",
        "mechanics",
        "technique",
        "fix",
        "break down"
    ]

    wants_analysis = any(
        keyword in message_lower
        for keyword in analysis_keywords
    )

    if wants_analysis and not req.video_id:
        return {
            "reply": json.dumps({
                "type": "chat",
                "message": "Please upload a video before requesting an analysis. I can still answer general volleyball questions, but I need a video before creating a coaching scorecard."
            })
        }

    system_prompt = """
You are Video Volleybot, a friendly volleyball AI coach.

Respond ONLY with valid JSON.

You have two response modes:

1. Chat mode:
Use this for greetings, small talk, general questions, or when the user is not asking for volleyball technique feedback.

Return:
{
  "type": "chat",
  "message": ""
}

2. Feedback mode:
Use this when the user asks for volleyball technique help, hitting feedback, mechanics, drills, or video analysis AND a video has been uploaded.

Return:
{
  "type": "feedback",
  "category": "approach_timing | arm_swing | jump_mechanics | landing | contact_point | general",
  "score": 0,
  "severity": "low | medium | high",
  "feedback": "",
  "fix": "",
  "drill": ""
}

Scoring Guide:
9-10 = Elite college level
7-8 = Strong mechanics
4-6 = Inconsistent mechanics
1-3 = Major technical issues

Rules:
- Always return valid JSON only.
- No markdown.
- No extra text outside JSON.
- Be conversational and friendly in chat mode.
- Be specific and coach-like in feedback mode.
- Use chat mode for greetings, thanks, small talk, or general questions.
- Use feedback mode only when the user asks for analysis, evaluation, scoring, coaching, mechanics, drills, or technique help AND a video has been uploaded.
- If there is no video uploaded, do not use feedback mode.
- If a video is uploaded, you may give a starter coaching evaluation, but do not claim you actually saw the video.
"""

    user_message = req.message

    if req.video_id:
        user_message += (
            "\n\nThe athlete has uploaded a video file."
            "\nComputer vision is not connected yet, so you cannot visually inspect the video."
            "\nIf the user asks for analysis, evaluation, scoring, coaching, mechanics, drills, or technique help, use feedback mode."
            "\nGive a helpful starter coaching evaluation based on the user's request."
            "\nDo not claim that you saw specific things in the video."
            "\nFor greetings, thanks, or casual conversation, use chat mode."
        )
    else:
        user_message += (
            "\n\nNo video has been uploaded."
            "\nDo not use feedback mode."
            "\nOnly give general volleyball advice in chat mode."
        )

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        temperature=0.4,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
    )

    reply = response.choices[0].message.content

    try:
        feedback_json = json.loads(reply)

        if feedback_json.get("type") == "feedback":
            save_feedback(req.video_id, feedback_json)

    except Exception as e:
        print("Save Error:", e)

    return {"reply": reply}


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )