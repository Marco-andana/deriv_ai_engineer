from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import uvicorn

# Import your new custom functions
from retrieval import retrieve_relevant_chunks
from generation import generate_answer_from_chunks

app = FastAPI(title="RAG Generation API")

class QueryRequest(BaseModel):
    question: str

# This Pydantic model perfectly matches your image
class QueryResponse(BaseModel):
    answer_label: str
    answer: str
    citations: List[str]

@app.post("/generate", response_model=QueryResponse)
async def generate_answer(request: QueryRequest):
    user_question = request.question
    
    # 1. Retrieve the data
    top_chunks = retrieve_relevant_chunks(user_question) 
    
    # 2. Generate the exact JSON format
    generation_result = generate_answer_from_chunks(user_question, top_chunks) 
    
    # 3. Return it (FastAPI will automatically validate it against QueryResponse)
    return generation_result

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)