from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag import ask_question
from evaluation import evaluate_rag

app = FastAPI(title="Persona Chatbot API")

# Allow CORS for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request model
class QueryRequest(BaseModel):
    question: str

@app.get("/")
def root():
    return {"message": "Persona Chatbot API is running"}

@app.post("/ask")
def ask(request: QueryRequest):
    response = ask_question(request.question)
    return response

@app.get("/evaluate")
def evaluate(num_samples: int = 20):
    similarities, avg_similarity = evaluate_rag(num_samples)
    return {"num_samples": num_samples, "average_similarity": avg_similarity, "similarities": similarities}