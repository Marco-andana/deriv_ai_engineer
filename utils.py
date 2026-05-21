import json
import hashlib
import os
from datetime import datetime, timezone

def log_llm_call(stage, query_id, provider, model, prompt_text, input_artifacts, output_artifact, log_file="artifacts/llm_calls.jsonl"):
    """Appends a single LLM call record to a .jsonl log file."""
    
    # 1. Create a hash of the prompt string to track prompt versions
    prompt_hash = hashlib.sha256(prompt_text.encode('utf-8')).hexdigest()
    
    # 2. Generate an exact ISO-8601 UTC timestamp
    timestamp = datetime.now(timezone.utc).isoformat()
    
    # 3. Build the record matching your exact schema
    log_record = {
        "stage": stage,
        "query_id": query_id,
        "timestamp": timestamp,
        "provider": provider,
        "model": model,
        "prompt_hash": prompt_hash,
        "input_artifacts": input_artifacts,
        "output_artifact": output_artifact
    }
    
    # 4. Append the JSON string to the file as a new line
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        # We don't use indent=4 here because JSONL requires the object to be on a single line
        f.write(json.dumps(log_record, ensure_ascii=False) + "\n")