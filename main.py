from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import OpenAI
import os
import asyncio

app = FastAPI()

# CORS — keep this for frontend (Netlify/anywhere)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class ChatRequest(BaseModel):
    message: str

async def stream_response(request: ChatRequest):
    """Generator that streams OpenAI tokens as SSE (Server-Sent Events)"""
    try:
        stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": request.message}],
            stream=True,               # ← This enables streaming
            temperature=0.7,
            max_tokens=4096,
        )

        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                content = chunk.choices[0].delta.content
                yield f"data: {content}\n\n"   # SSE format
            await asyncio.sleep(0)  # Allow other requests to run

        yield "data: [DONE]\n\n"  # Signal end of stream

    except Exception as e:
        yield f"data: Error: {str(e)}\n\n"
        yield "data: [DONE]\n\n"

@app.post("/chat")
async def chat(request: ChatRequest):
    return StreamingResponse(
        stream_response(request),
        media_type="text/event-stream"
    )

@app.get("/")
def root():
    return {"status": "ok"}
