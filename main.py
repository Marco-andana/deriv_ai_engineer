import json
import os
from retrieval import retrieve_context
from generation import generate_grounded_answer
from utils import log_llm_call

def run_rag_pipeline(query_id: str, question: str):
    """Executes the full RAG pipeline and saves all artifacts."""
    
    print(f"--- Starting Pipeline for {query_id} ---")
    os.makedirs("artifacts", exist_ok=True)
    
    # 1. RETRIEVAL
    print("Retrieving context...")
    retrieval_data = retrieve_context(question, query_id, top_k=3)
    
    retrieval_artifact_path = f"artifacts/retrieval_{query_id}.json"
    with open(retrieval_artifact_path, "w", encoding="utf-8") as f:
        json.dump(retrieval_data, f, indent=4)
        
    # 2. GENERATION
    print("Generating grounded answer...")
    # Notice how we pass the top_k list directly from memory, no need to re-read the JSON
    generation_data, full_prompt = generate_grounded_answer(
        query_id=query_id, 
        question=question, 
        top_chunks=retrieval_data["top_k"],
        model="llama3.1:8b"
    )
    
    generation_artifact_path = f"artifacts/generation_{query_id}.json"
    with open(generation_artifact_path, "w", encoding="utf-8") as f:
        json.dump(generation_data, f, indent=4)
        
    # 3. LOGGING
    print("Logging LLM call...")
    log_llm_call(
        stage="generation",
        query_id=query_id,
        provider="ollama",
        model="llama3.1:8b",
        prompt_text=full_prompt,
        input_artifacts=[retrieval_artifact_path],
        output_artifact=generation_artifact_path
    )
    
    print(f"Pipeline complete! \n{generation_data['answer']}\n")
    return generation_data

# --- Run the Pipeline ---
if __name__ == "__main__":
    test_query_id = "Q1"
    test_question = "What happens if I lose my authenticator app?"
    
    final_result = run_rag_pipeline(test_query_id, test_question)