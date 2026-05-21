import json
import os
import re

# Define the expected paths
ARTIFACT_DIR = "artifacts"
RETRIEVAL_FILE = os.path.join(ARTIFACT_DIR, "retrieval.json")
GENERATION_FILE = os.path.join(ARTIFACT_DIR, "generation.json")
EVAL_FILE = os.path.join(ARTIFACT_DIR, "eval.json")

# Define controlled vocabularies based on your pipeline
CONTROLLED_ANSWER_LABELS = ["grounded_answer", "error", "unknown"]
CONTROLLED_EVAL_STATUSES = ["hit", "partial_hit", "miss"]

def run_validation():
    print("--- Starting Validation Suite ---")
    all_passed = True

    def assert_check(condition, success_msg, fail_msg):
        nonlocal all_passed
        if condition:
            print(f"[PASS] {success_msg}")
        else:
            print(f"[FAIL] {fail_msg}")
            all_passed = False

    # 1. Check that required artifacts exist
    artifacts_exist = all(os.path.exists(f) for f in [RETRIEVAL_FILE, GENERATION_FILE, EVAL_FILE])
    assert_check(artifacts_exist, "Required artifacts exist", f"Missing one or more required files in {ARTIFACT_DIR}")

    if not artifacts_exist:
        print("Cannot proceed with deep validation. Missing files.")
        return

    # 2. Check JSON files are valid
    try:
        with open(RETRIEVAL_FILE, "r", encoding="utf-8") as f: retrieval_data = json.load(f)
        with open(GENERATION_FILE, "r", encoding="utf-8") as f: generation_data = json.load(f)
        with open(EVAL_FILE, "r", encoding="utf-8") as f: eval_data = json.load(f)
        assert_check(True, "All JSON files are valid", "")
    except json.JSONDecodeError as e:
        assert_check(False, "", f"JSON validation failed: {e}")
        return

    # 3. Check all queries were processed (comparing retrieval query_id to generation query_id)
    retrieval_query = retrieval_data.get("query_id")
    generation_query = generation_data.get("query_id")
    assert_check(
        retrieval_query == generation_query and retrieval_query is not None, 
        "All queries were processed logically (IDs match across steps)", 
        "Mismatch between retrieval and generation query IDs"
    )

    # 4. Check each query has at least 3 retrieved chunks
    top_k_chunks = retrieval_data.get("top_k", [])
    assert_check(
        len(top_k_chunks) >= 3, 
        "Query has at least 3 retrieved chunks", 
        f"Only found {len(top_k_chunks)} chunks in retrieval.json"
    )

    # 5. Check retrieval scores are numeric
    scores_are_numeric = all(isinstance(chunk.get("score"), (int, float)) for chunk in top_k_chunks)
    assert_check(scores_are_numeric, "Retrieval scores are purely numeric", "Found non-numeric scores in retrieval")

    # 6. Check answer labels use only controlled vocabulary
    answer_label = generation_data.get("answer_label")
    assert_check(
        answer_label in CONTROLLED_ANSWER_LABELS,
        f"Answer label '{answer_label}' is in controlled vocabulary",
        f"Invalid answer label: {answer_label}. Must be one of {CONTROLLED_ANSWER_LABELS}"
    )

    # 7. Check grounded answers include citations
    citations = generation_data.get("citations", [])
    if answer_label == "grounded_answer":
        assert_check(
            len(citations) > 0,
            "Grounded answer includes citations",
            "Answer is labeled 'grounded_answer' but contains no citations"
        )
    else:
        print("[SKIP] Answer is not a grounded_answer, skipping citation count check")

    # 8. Check citations refer ONLY to retrieved chunks
    retrieved_chunk_ids = {chunk.get("chunk_id") for chunk in top_k_chunks}
    invalid_citations = []
    
    # Extract IDs from the string format: [Document Title §chunk_id]
    for citation in citations:
        match = re.search(r'§([^\]]+)', citation)
        if match:
            cited_id = match.group(1).strip()
            if cited_id not in retrieved_chunk_ids:
                invalid_citations.append(cited_id)
        else:
            invalid_citations.append(citation) # Malformed citation

    assert_check(
        len(invalid_citations) == 0,
        "Citations refer only to retrieved chunks",
        f"Found citations pointing to unknown or unretrieved chunks: {invalid_citations}"
    )

    # 9. Check evaluation statuses use only controlled vocabulary
    evaluations = eval_data.get("evaluations", [])
    invalid_statuses = [e for e in evaluations if e.get("retrieval_status") not in CONTROLLED_EVAL_STATUSES]
    assert_check(
        len(invalid_statuses) == 0,
        "Evaluation statuses use controlled vocabulary",
        "Found invalid retrieval statuses in eval.json"
    )

    # 10. Check aggregate evaluation summary is present
    has_summary = "summary" in eval_data and isinstance(eval_data["summary"], dict)
    assert_check(
        has_summary,
        "Aggregate evaluation summary is present",
        "eval.json is missing the 'summary' object"
    )

    print("\n--- Validation Complete ---")
    if all_passed:
        print("✅ SUCCESS: All validation checks passed perfectly!")
    else:
        print("❌ FAILED: One or more validation checks failed. See logs above.")

if __name__ == "__main__":
    run_validation()