import time
import json
import re
import pprint
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

FILE_PATH = "data/RAG Data/POJK 4 Tahun 2016 TENTANG PENILAIAN TINGKAT KESEHATAN BANK UMUM.pdf"

persist_dir = './chroma_db_bankmas'
collection_name = "bankmas_collection"

# 1. LOAD DOCUMENTS
print(f"Membuat dokumen dari {FILE_PATH}")
loader = PyMuPDFLoader(FILE_PATH)
docs = loader.load()
print(f"Berhasil memuat {len(docs)} halaman.")

# pprint.pp(docs[0].metadata)

print("Membersihkan artifacts (nomor halaman, header)...")

def clean_text(text):
    # 1. Hapus nomor halaman format "- 1 -", "- 12 -", " - 12 -"
    # Pola: spasi opsional + tanda hubung + angka + tanda hubung
    text = re.sub(r'\s*-\s*\d+\s*-', '', text)
    
    # 2. (Opsional) Hapus header berulang seperti "SALINAN PERATURAN..."
    # Hati-hati, jangan hapus jika itu bagian dari isi penting
    # text = text.replace("SALINAN\nPERATURAN OTORITAS JASA KEUANGAN", "")
    
    # 3. Rapikan multiple newlines yang berlebihan
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()

# Terapkan ke semua halaman
for doc in docs:
    doc.page_content = clean_text(doc.page_content)

print("Pembersihan selesai.")

# 2. CHUNKING DOCUMENTS
print("Memecah dokument menjadi chunk")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
texts = text_splitter.split_documents(docs)
print(f"Berhasil memecah menjadi {len(texts)} chunk.")

# ===== MENYIMPAN DATA KE JSON ======
print("Menyiapkan data untuk disimpan kedalam JSON")

print("\nKonversi oobject (langchain) document ke dictionary")
json_data = []
i = 0
for chunk in texts:
    i += 1
    item = {
        "content": chunk.page_content, # Isi konten
        # "metadata": chunk.metadata # Meta data info halaman, file
        "chunk_id": i,
    }
    json_data.append(item)

output_json_file = "fixed_length_chunk.json"

# tulis ke file
with open(output_json_file, 'w', encoding='utf-8') as f:
    # ensure ascii = false agar karakter non-ASCII (misal: Indonesia) tersimpan dengan benar
    json.dump(json_data, f, ensure_ascii=False, indent=4)

print(f"Berhasil menyimpan {len(json_data)} potongan teks ke file: {output_json_file}")

# 3. EMBEDDING AND STORING DOCUMENTS
print(f"Memulai embedding dan menyimpan {len(texts)} potongan teks ke vector database")
start_time = time.time()

embeddings = OllamaEmbeddings(model='nomic-embed-text')
vector_store = Chroma(
    collection_name=collection_name, # Change for every chunking different method
    embedding_function=embeddings,
    persist_directory=persist_dir,
)

vector_store.add_documents(documents=texts)

end_time = time.time()
print(f"Proses selesai dalam {end_time - start_time:.2f} detik.")
print(f"Vector database Anda siap di: {persist_dir}")