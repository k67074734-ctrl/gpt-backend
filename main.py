from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from openai import OpenAI
import os
import asyncio

app = FastAPI()

# ---- CORS (Netlify safe) ----
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = (
    "You are a helpful, precise AI assistant. "
    "Use Markdown formatting. "
    "Use proper code blocks with language tags. "
    "Be concise but complete."
)

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": req.message}
            ])

        async def generator():
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.get("content"):
                    yield chunk.choices[0].delta["content"]
                    # VERY IMPORTANT FOR RENDER FREE + MOBILE
                    await asyncio.sleep(0)

        return StreamingResponse(
            generator(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no"
            }
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

@app.get("/")
def health():
    return {"status": "alive"}
