import json
import os
import chromadb

 #======== TO RUN SEPERATELY ========

# 1. Connect to your existing Chroma database
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="help_center_kb_v2")

# 2. Define your query details
query_id = "Q1"
question = "What happens if I lose my authenticator app?"

# 3. Perform the search, specifically asking for the top 3 (top_k=3)
results = collection.query(
    query_texts=[question],
    n_results=3
)

# 4. Format the output to match your requested JSON schema
top_k_list = []

# Chroma returns results in a list of lists (e.g., results['ids'][0]), 
# so we loop through the first item in each list.
for i in range(len(results['ids'][0])):
    
    # Extract the data
    chunk_id = results['ids'][0][i]
    doc_title = results['metadatas'][0][i]['doc_title']
    
    # Chroma returns 'distances'. We cast to float to ensure it's strictly numeric.
    # Note: For Chroma's default distance metric, a lower score means a better match.
    score = float(results['distances'][0][i]) 
    
    chunk_text = results['documents'][0][i]
    
    # Build the dictionary for this specific chunk
    chunk_data = {
        "rank": i + 1,            # Rank 1, 2, 3...
        "chunk_id": chunk_id,
        "doc_title": doc_title,
        "score": score,
        "chunk_text": chunk_text
    }
    
    top_k_list.append(chunk_data)

# Create the final wrapper object
final_output = {
    "query_id": query_id,
    "question": question,
    "top_k": top_k_list
}

# 5. Save the output
# First, ensure the 'artifacts' directory exists so we don't get a FileNotFoundError
os.makedirs("artifacts", exist_ok=True)

# Save the JSON file
output_path = "artifacts/retrieval.json"
with open(output_path, "w", encoding="utf-8") as file:
    json.dump(final_output, file, indent=4, ensure_ascii=False)

print(f"Successfully saved {len(top_k_list)} results to {output_path}!")

def retrieve_context(question: str, query_id: str, top_k: int = 3, db_path: str = "./chroma_db") -> dict:
    """Queries ChromaDB and returns the formatted retrieval payload."""
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection(name="help_center_kb_v2")
    
    results = collection.query(query_texts=[question], n_results=top_k)
    
    top_k_list = []
    for i in range(len(results['ids'][0])):
        top_k_list.append({
            "rank": i + 1,
            "chunk_id": results['ids'][0][i],
            "doc_title": results['metadatas'][0][i]['doc_title'],
            "score": float(results['distances'][0][i]),
            "chunk_text": results['documents'][0][i]
        })
        
    return {
        "query_id": query_id,
        "question": question,
        "top_k": top_k_list
    }

def retrieve_relevant_chunks(question: str, top_k: int = 3, db_path: str = "./chroma_db") -> list:
    """
    Queries the local ChromaDB and returns a list of relevant text chunks.
    """
    try:
        client = chromadb.PersistentClient(path=db_path)
        collection = client.get_collection(name="help_center_kb_v2")
        
        results = collection.query(query_texts=[question], n_results=top_k)
        
        chunks = []
        # Check if we got results
        if results['ids'] and len(results['ids'][0]) > 0:
            for i in range(len(results['ids'][0])):
                chunks.append({
                    "chunk_id": results['ids'][0][i],
                    "doc_title": results['metadatas'][0][i]['doc_title'],
                    "chunk_text": results['documents'][0][i]
                })
        return chunks
    except Exception as e:
        print(f"Retrieval error: {e}")
        return []