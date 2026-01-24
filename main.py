from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import OpenAI
import os
import asyncio

app = FastAPI()

# CORS — allow all origins for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class ChatRequest(BaseModel):
    message: str

async def stream_response(request: ChatRequest):
    """
    Generator that streams OpenAI tokens as Server-Sent Events (SSE).
    Each token is sent immediately with proper formatting.
    """
    try:
        # Create streaming completion from OpenAI
        stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": request.message
                }
            ],
            stream=True,               # Enable streaming mode
            temperature=0.7,           # Balance between creativity and coherence
            max_tokens=4096,           # Maximum response length
            top_p=0.95,               # Nucleus sampling for diversity
        )

        # Stream each token as it arrives
        for chunk in stream:
            # Check if chunk contains content
            if chunk.choices[0].delta.content is not None:
                token = chunk.choices[0].delta.content
                
                # Send token in SSE format
                yield f"data: {token}\n\n"
            
            # Allow other requests to process
            await asyncio.sleep(0)

        # Signal end of stream
        yield "data: [DONE]\n\n"

    except Exception as e:
        # Send error message in SSE format
        error_msg = str(e)
        yield f"data: Error: {error_msg}\n\n"
        yield "data: [DONE]\n\n"

@app.post("/chat")
async def chat(request: ChatRequest):
    """
    POST endpoint for chat requests.
    Returns a streaming response with SSE format.
    """
    # Validate message is not empty
    if not request.message or not request.message.strip():
        return StreamingResponse(
            (f"data: Error: Message cannot be empty\n\ndata: [DONE]\n\n" for _ in range(1)),
            media_type="text/event-stream"
        )
    
    # Return streaming response
    return StreamingResponse(
        stream_response(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable proxy buffering
        }
    )

@app.get("/")
def root():
    """Health check endpoint"""
    return {"status": "ok", "message": "KrushnGPT Backend is running"}

@app.get("/health")
def health():
    """Extended health check endpoint"""
    return {
        "status": "healthy",
        "service": "KrushnGPT Backend",
        "version": "1.0"
    }
