import json
import os
import re

# 1. Load the generation and retrieval artifacts
with open("artifacts/retrieval.json", "r", encoding="utf-8") as f:
    retrieval_data = json.load(f)

with open("artifacts/generation.json", "r", encoding="utf-8") as f:
    generation_data = json.load(f)

raw_answer = generation_data["answer"]
retrieved_chunks = retrieval_data["top_k"]

# 2. Prepare regex to identify and remove citations (e.g., [Title §chunk_1])
citation_pattern = re.compile(r'\[.*?§.*?\]')

# Split the answer into sentences based on periods
# We filter out empty strings in case the answer ends with a period
raw_sentences = [s.strip() for s in raw_answer.split('.') if s.strip()]

sentence_results = []
all_grounded = True

# 3. Perform the exact substring check for each sentence
for raw_sentence in raw_sentences:
    # Remove the citation block from the sentence
    clean_sentence = re.sub(citation_pattern, '', raw_sentence).strip()
    
    if not clean_sentence:
        continue
        
    is_grounded = False
    matched_chunk_id = None
    
    # Check if this exact clean string exists anywhere inside our retrieved chunks
    for chunk in retrieved_chunks:
        # The 'in' keyword in Python performs an exact, case-sensitive substring match
        if clean_sentence in chunk["chunk_text"]:
            is_grounded = True
            matched_chunk_id = chunk["chunk_id"]
            break # Stop looking once we find a match
            
    # Record the result for this specific sentence
    sentence_results.append({
        "raw_sentence": raw_sentence,
        "clean_text_checked": clean_sentence,
        "is_grounded": is_grounded,
        "matched_chunk_id": matched_chunk_id
    })
    
    # If even one sentence fails the substring check, the overall answer is not fully grounded
    if not is_grounded:
        all_grounded = False

# 4. Build the final grounding report
grounding_output = {
    "query_id": generation_data.get("query_id", "unknown"),
    "is_fully_grounded": all_grounded,
    "total_sentences": len(sentence_results),
    "grounded_sentences": sum(1 for s in sentence_results if s["is_grounded"]),
    "sentences_details": sentence_results
}

# 5. Save the output to artifacts
os.makedirs("artifacts", exist_ok=True)
output_path = "artifacts/grounding_check.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(grounding_output, f, indent=4, ensure_ascii=False)

print(f"Grounding check complete! Fully grounded: {all_grounded}")
print(f"Results saved to {output_path}")