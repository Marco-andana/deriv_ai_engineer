import json
import chromadb

# 1. Load your chunked JSON data
with open('artifacts/chunks.json', 'r', encoding='utf-8') as f:
    all_custom_chunks = json.load(f)

# 2. Initialize a persistent ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")

# 3. Create a new collection (or get it if it already exists)
# Note: If you ran the old script, you might want to use a fresh collection name 
# or delete the old one to avoid mixing old ID formats with new ones.
collection = client.get_or_create_collection(name="help_center_kb_v2")

# 4. Prepare the lists for Chroma
documents = []
metadatas = []
ids = []

for chunk in all_custom_chunks:
    documents.append(chunk["text"])
    
    # IMPORTANT: Convert the integer chunk_id (1, 2, 3...) to a string ("1", "2", "3"...)
    ids.append(str(chunk["chunk_id"]))
    
    # Keep the metadata structure intact
    metadatas.append({
        "doc_title": chunk["doc_title"],
        "section": chunk["section"],
        "start_char": chunk["start_char"],
        "end_char": chunk["end_char"]
    })

# 5. Embed and store the data
print(f"Preparing to embed {len(documents)} chunks...")

# collection.add() creates the embeddings automatically using Chroma's default model
collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)

print("Successfully embedded all chunks into ChromaDB!")