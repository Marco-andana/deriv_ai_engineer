import json
import os
import ollama

# ====== TO RUN SEPERATELY ======

# 1. Load the retrieval results from the previous step
with open("artifacts/retrieval.json", "r", encoding="utf-8") as f:
    retrieval_data = json.load(f)

query_id = retrieval_data["query_id"]
question = retrieval_data["question"]
top_chunks = retrieval_data["top_k"]

# 2. Format the chunks into a readable context block for the LLM
context_text = ""
for chunk in top_chunks:
    context_text += f"--- START CHUNK ---\n"
    context_text += f"Chunk ID: {chunk['chunk_id']}\n"
    context_text += f"Document Title: {chunk['doc_title']}\n"
    context_text += f"Text: {chunk['chunk_text']}\n"
    context_text += f"--- END CHUNK ---\n\n"

# 3. Construct the strict System Prompt
system_prompt = """
You are a strict, helpful answering assistant. You must answer the user's question based ONLY on the provided context. If the context does not contain the answer, you must state that you do not know.

### Citation Rules:
Every sentence in your answer MUST include a citation at the end.
The citation format must be exactly: [Document Title §Chunk ID]
Citation must refer to retrieved chunks only
Do not cite chunks that were not retrieved
Example: Bank withdrawals may take 1 to 3 business days. [Cash withdrawal processing §chunk_2]

### Output Format:
You must return a valid JSON object matching this exact schema, and nothing else:
{
  "query_id": "string",
  "answer_label": "grounded_answer",
  "answer": "string with [Title §ID] citations", -- example "You can reset your authenticator app by going to the security settings of your account and following the instructions. [Authenticator app reset §chunk_3]"
  "citations": ["list of string citations used"], -- example ["[Cash withdrawal processing §chunk_2]", "[Account verification §chunk_5]"]
  "used_chunk_ids": ["list of string chunk IDs used"] --example ["chunk_1", "chunk_2"]
}
"""

# 4. Call Ollama with JSON mode enabled
# Change 'llama3' to whichever specific model version you are using (e.g., 'llama3:8b')
print("Asking Llama to generate the answer...")

response = ollama.chat(
    model='llama3.1:8b',
    format='json', # This forces Ollama to output valid JSON
    options={
        'temperature': 0.0 # Keep it strict and factual
    },
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}\nQuery ID: {query_id}"}
    ]
)

# 5. Parse the JSON string returned by Llama
# Ollama returns the text inside response['message']['content']
generation_output = json.loads(response['message']['content'])

# 6. Save the final generation artifact
os.makedirs("artifacts", exist_ok=True)
output_path = "artifacts/generation.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(generation_output, f, indent=4, ensure_ascii=False)

print(f"Successfully generated grounded answer and saved to {output_path}!")
print(json.dumps(generation_output, indent=4))

def generate_grounded_answer(query_id: str, question: str, top_chunks: list, model: str = "llama3.1:8b") -> tuple:
    """Generates the grounded answer via Ollama. Returns (json_data, full_prompt_string)."""
    context_text = ""
    for chunk in top_chunks:
        context_text += f"--- START CHUNK ---\nChunk ID: {chunk['chunk_id']}\nDocument Title: {chunk['doc_title']}\nText: {chunk['chunk_text']}\n--- END CHUNK ---\n\n"

    system_prompt = """
You are a strict, helpful answering assistant. You must answer the user's question based ONLY on the provided context. If the context does not contain the answer, you must state that you do not know.

### Citation Rules:
Every sentence in your answer MUST include a citation at the end.
The citation format must be exactly: [Document Title §Chunk ID]

### Output Format:
You must return a valid JSON object matching this exact schema:
{
  "query_id": "string",
  "answer_label": "grounded_answer",
  "answer": "string with citations",
  "citations": ["list of string citations used"],
  "used_chunk_ids": ["list of string chunk IDs used"]
}
"""
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {question}\nQuery ID: {query_id}"
    full_prompt_text = system_prompt + "\n\n" + user_prompt

    response = ollama.chat(
        model=model,
        format='json',
        options={'temperature': 0.0},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    
    generation_output = json.loads(response['message']['content'])
    return generation_output, full_prompt_text

def generate_answer_from_chunks(question: str, chunks: list, model: str = "llama3.1:8b") -> dict:
    """
    Takes the retrieved chunks and forces the LLM to generate an answer
    matching the exact required JSON schema.
    """
    # 1. Format the context for the LLM
    context_text = ""
    for chunk in chunks:
        context_text += f"--- START ---\n"
        context_text += f"ID: {chunk['chunk_id']}\n"
        context_text += f"Title: {chunk['doc_title']}\n"
        context_text += f"Text: {chunk['chunk_text']}\n"
        context_text += f"--- END ---\n\n"

    # 2. Strict System Prompt defining the exact schema from your image
    system_prompt = """
    You are a precise answering assistant. Answer the user's question based ONLY on the provided context.
    If the context does not contain the answer, say you do not know.

    ### Citation Rules:
    Every factual sentence MUST end with a citation formatted as: [Document Title §Chunk ID]
    Example: Bank withdrawals take 3 days. [Cash withdrawal processing §chunk_2]

    ### Required Output Format:
    You MUST return a valid JSON object matching EXACTLY this schema, and nothing else:
    {
      "answer_label": "grounded_answer",
      "answer": "your detailed answer string with citations included at the end of sentences",
      "citations": ["list", "of", "exact", "citation", "strings", "used", "in", "the", "answer"]
    }
    """

    # 3. Call Ollama with JSON mode enabled
    try:
        response = ollama.chat(
            model=model,
            format='json', # Forces valid JSON output
            options={'temperature': 0.0}, # Keep it deterministic and strict
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}"}
            ]
        )
        
        # Parse the JSON string returned by Ollama into a Python dictionary
        result_dict = json.loads(response['message']['content'])
        
        # Fallback safety: Ensure the label is always present
        if "answer_label" not in result_dict:
            result_dict["answer_label"] = "grounded_answer"
            
        return result_dict

    except Exception as e:
        print(f"Generation error: {e}")
        # Return a safe fallback that still matches your schema if the LLM fails
        return {
            "answer_label": "error",
            "answer": "Sorry, an error occurred during generation.",
            "citations": []
        }