import json
import os

# 1. Mock Evaluation Dataset
# In a real workflow, you would load your test dataset and query your ChromaDB 
# to populate 'retrieved_doc_titles_top3' dynamically.
test_cases = [
    {
        "query_id": "Q1",
        "expected_doc_titles": ["Cash withdrawal processing"],
        "retrieved_doc_titles_top3": ["Cash withdrawal processing", "Demo account behaviour", "Fee structure"]
    },
    {
        "query_id": "Q2",
        "expected_doc_titles": ["Password reset", "2FA setup"],
        "retrieved_doc_titles_top3": ["Password reset", "Login issues", "General Security"]
    },
    {
        "query_id": "Q3",
        "expected_doc_titles": ["Account deletion"],
        "retrieved_doc_titles_top3": ["Billing history", "Refund policy", "Contact support"]
    }
]

evaluations = []
hits = 0
partial_hits = 0
misses = 0

# 2. Process each query
for case in test_cases:
    # Convert lists to sets for easy mathematical intersection
    expected_set = set(case["expected_doc_titles"])
    retrieved_set = set(case["retrieved_doc_titles_top3"])
    
    # Find overlapping titles
    matched_titles = expected_set.intersection(retrieved_set)
    
    # Logic for hits, partial hits, and misses
    if len(matched_titles) == len(expected_set) and len(expected_set) > 0:
        status = "hit"
        explanation = "All expected titles found in top 3"
        hits += 1
        matched = True
    elif len(matched_titles) > 0:
        status = "partial_hit"
        explanation = f"Found {len(matched_titles)} out of {len(expected_set)} expected titles in top 3"
        partial_hits += 1
        matched = True
    else:
        status = "miss"
        explanation = "No expected titles found in top 3"
        misses += 1
        matched = False
        
    # Build the individual evaluation record
    eval_record = {
        "query_id": case["query_id"],
        "expected_doc_titles": case["expected_doc_titles"],
        "retrieved_doc_titles_top3": case["retrieved_doc_titles_top3"],
        "retrieval_status": status,
        "matched_expected_title": matched,
        "explanation": explanation
    }
    
    evaluations.append(eval_record)

# 3. Calculate Aggregate Metrics
total_queries = len(test_cases)
# Hit rate is usually calculated by treating both full hits and partial hits as successes 
# (meaning at least some correct context was provided to the LLM).
successful_queries = hits + partial_hits
top3_hit_rate = successful_queries / total_queries if total_queries > 0 else 0.0

summary = {
    "top3_hit_rate": round(top3_hit_rate, 2),
    "total_queries": total_queries,
    "hits": hits,
    "partial_hits": partial_hits,
    "misses": misses
}

# 4. Construct Final JSON Structure
final_eval_output = {
    "summary": summary,
    "evaluations": evaluations
}

# 5. Save to artifacts/eval.json
os.makedirs("artifacts", exist_ok=True)
output_path = "artifacts/eval.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(final_eval_output, f, indent=4, ensure_ascii=False)

print(f"Successfully evaluated {total_queries} queries!")
print(f"Saved evaluation metrics to {output_path}")