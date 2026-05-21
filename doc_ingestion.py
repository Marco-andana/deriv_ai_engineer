from pathlib import Path
import glob
import os
import json
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

FOLDER_PATH = "kb/"
OUTPUT_JSON = "artifacts/chunks.json"
persist_dir = './chroma_db_deriv'
collection_name = "deriv_collection"

print(f"Loading documents from {FOLDER_PATH}")

all_documents = {}

# Set the path to your folder
folder_path = Path('kb')

# Loop through every .txt file in that folder
for file_path in folder_path.glob('*.txt'):
    with open(file_path, 'r', encoding='utf-8') as file:
        # Save the content to the dictionary using the filename as the key
        all_documents[file_path.name] = file.read()

# Now you can access specific files by their name:
# print(all_documents['file1.txt'])

# Or print all filenames that were loaded:
print(f"Loaded {len(all_documents)} files: {list(all_documents.keys())}")

for name, content in all_documents.items():
    print(f"--- Document: {name} ---")
    # Print just the first 100 characters of each file
    print(content[:100] + "...\n")

print("chunking")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", " ", ""]
)

chunked_documents = {}

for filename, content in all_documents.items():
    # This automatically breaks the single string into a list of chunks
    chunks = text_splitter.split_text(content)
    chunked_documents[filename] = chunks

print("Chunking complete!")

# Example: Print the first chunk of the first file
first_file = list(chunked_documents.keys())[0]
print(f"\n--- First chunk of {first_file} ---")
print(chunked_documents[first_file][0])

# ==== Saving to JSON ====

all_custom_chunks = []
chunk_size = 1000
overlap = 200

# 1. Initialize the global counter outside the file loop
global_chunk_id = 1

for file_path in glob.glob('kb/*.txt'):
    with open(file_path, 'r', encoding='utf-8') as file:
        raw_text = file.read()
        
    title_match = re.search(r'^Title:\s*(.+)', raw_text, re.MULTILINE | re.IGNORECASE)
    section_match = re.search(r'^Section:\s*(.+)', raw_text, re.MULTILINE | re.IGNORECASE)
    
    doc_title = title_match.group(1).strip() if title_match else "Unknown Title"
    section = section_match.group(1).strip() if section_match else "Unknown Section"
    
    body_start_idx = 0
    if section_match:
        body_start_idx = section_match.end()
    elif title_match:
        body_start_idx = title_match.end()
        
    while body_start_idx < len(raw_text) and raw_text[body_start_idx] in ['\n', '\r', ' ']:
        body_start_idx += 1
            
    body_text = raw_text[body_start_idx:]
    
    start = 0
    
    while start < len(body_text):
        end = min(start + chunk_size, len(body_text))
        chunk_text = body_text[start:end]
        
        chunk_data = {
            # 2. Assign the global ID, either as an integer or formatted string
            "chunk_id": global_chunk_id, 
            "doc_title": doc_title,
            "section": section,
            "text": chunk_text,
            "start_char": body_start_idx + start,
            "end_char": body_start_idx + end
        }
        
        all_custom_chunks.append(chunk_data)
        
        # 3. Increment the global counter
        global_chunk_id += 1
        
        if end == len(body_text):
            break
            
        start += (chunk_size - overlap)

with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(all_custom_chunks, f, indent=4, ensure_ascii=False)

print(f"Successfully processed {len(all_custom_chunks)} chunks!")