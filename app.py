from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import os
import uuid
import uvicorn

load_dotenv()

app = FastAPI(title="VideoVolleybot")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------
# Serve frontend
# -----------------------
@app.get("/")
def home():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# -----------------------
# Upload video
# -----------------------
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


# -----------------------
# Chat endpoint
# -----------------------
class ChatRequest(BaseModel):
    message: str
    video_id: str | None = None


@app.post("/chat")
def chat(req: ChatRequest):

    system_prompt = "You are VideoVolleybot, a volleyball coaching assistant."

    if req.video_id:
        system_prompt += (
            " The user has uploaded a volleyball hitting video. "
            "Give helpful coaching feedback and acknowledge it."
        )

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": req.message}
        ]
    )

    return {
        "reply": response.choices[0].message.content
    }


# -----------------------
# Run server
# -----------------------
if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)