import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# Step A: Setup paths
DATA_FOLDER = "./data"
CHROMA_PATH = "./chroma_db"

print("Starting the vectorization factory...")

# 1. Load the local PDF documents
all_files = os.listdir(DATA_FOLDER)
pdf_files = [f for f in all_files if f.lower().endswith('.pdf')]

if not pdf_files:
    print("Error: No PDFs found in /data.")
    exit()

target_pdf = os.path.join(DATA_FOLDER, pdf_files[0])
loader = PyPDFLoader(target_pdf)
raw_documents = loader.load()

# Step B: The Text Splitter (The Scissors)
# We chop text into blocks of 500 characters, with an overlap of 50 characters so sentences don't get cut in half.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

print("Chopping documents into smaller bite-sized chunks...")
chunks = text_splitter.split_documents(raw_documents)
print(f"Created {len(chunks)} text chunks from your PDF.")

# Step C: The Translator Engine (Embeddings)
# This connects directly to Ollama running on your Mac
embedding_engine = OllamaEmbeddings(model="nomic-embed-text")

# Step D: The Filing Cabinet (ChromaDB Vector Store)
print("Translating chunks into math vectors and saving to disk...")
vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_engine,
    persist_directory=CHROMA_PATH
)

print(f"Success! Digital filing cabinet created and saved inside folder: {CHROMA_PATH}")

# Step E: Let's test a search query!
query = "healthcare"
print(f"\nTesting database search for keyword: '{query}'...")
matching_docs = vector_db.similarity_search(query, k=1)

print("\n--- CLOSEST MATCHING CHUNK FOUND ---")
if matching_docs:
    print(matching_docs[0].page_content)
print("------------------------------------\n")