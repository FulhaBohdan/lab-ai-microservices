import os
import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="API Gateway Microservice")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

AI_SERVICE_URL = os.getenv("AI_SERVICE_URL", "http://ai-service:8001/predict")

class AnalyzeRequest(BaseModel):
    text: str

@app.get("/")
def health_check():
    return {"status": "Gateway is running"}

@app.post("/api/analyze")
async def analyze_text(req: AnalyzeRequest):
    async with httpx.AsyncClient() as client:
        response = await client.post(AI_SERVICE_URL, json={"text": req.text}, timeout=10.0)
        ai_data = response.json()
    return {
        "gateway": "gateway-service",
        "input_text": req.text,
        "result": ai_data
    }
