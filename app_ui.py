import os
import requests
from bs4 import BeautifulSoup
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# --- CONSTANTS & CONFIGURATION ---
DATA_DIR = "./data"
CHROMA_PATH = "./chroma_db"
URL = "https://www.crosscountry.in/"

# Streamlit Page Settings (This MUST be the first Streamlit command run)
st.set_page_config(page_title="CrossChat AI", page_icon="🤖", layout="centered")

# --- INITIALIZATION LOGIC (Runs once behind the scenes) ---
@st.cache_resource
def initialize_system():
    """Scrapes data, reads PDFs, chunks text, and initializes the vector database."""
    all_docs = []
    
    # 1. Scrape Web Content
    try:
        response = requests.get(URL, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, "html.parser")
            web_text = soup.get_text(separator="\n", strip=True)
            all_docs.append(Document(page_content=web_text, metadata={"source": URL}))
    except Exception:
        pass  # Silently skip if website is offline during startup

    # 2. Read PDF Files
    if os.path.exists(DATA_DIR):
        pdf_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
        for file in pdf_files:
            loader = PyPDFLoader(os.path.join(DATA_DIR, file))
            all_docs.extend(loader.load())

    # 3. Chunk Text & Create Vector Database
    if all_docs:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=50)
        chunks = text_splitter.split_documents(all_docs)
        
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        vector_db = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_PATH)
        return vector_db.as_retriever(search_kwargs={"k": 3})
    return None

# Wake up or fetch the database retriever
retriever = initialize_system()

# Set up the LLM Brain and Chat Rules
llm = OllamaLLM(model="llama3.2:3b")
PROMPT_TEMPLATE = """
You are CrossChat, an elite AI assistant for Cross Country Healthcare India.
Answer the question below using ONLY the provided context. If you don't know the answer, say 'I cannot find that in my documents.' Do not invent answers.

Context:
{context}

Question:
{question}
"""
prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

# --- USER INTERFACE (UI) LAYOUT ---
st.title("🤖 CrossChat AI Portal")
st.subheader("Interactive Knowledge Companion")
st.markdown("---")

# Initialize Chat Memory (Session State) so messages don't disappear
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am CrossChat. Ask me anything about Cross Country Healthcare or your uploaded documents!"}
    ]

# Display older chat messages from history onto the screen
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User Chat Input Box
if user_query := st.chat_input("Type your message here..."):
    
    # 1. Show what the user just typed
    with st.chat_message("user"):
        st.write(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # 2. Generate AI Answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if retriever:
                # Pull matching snippets from the database
                matching_docs = retriever.invoke(user_query)
                context = "\n\n".join([doc.page_content for doc in matching_docs])
                
                # Format the question into our prompt and ask Llama
                final_prompt = prompt_template.format(context=context, question=user_query)
                ai_response = llm.invoke(final_prompt)
            else:
                ai_response = "System error: No data found to analyze."
            
            st.write(ai_response)
            
    # Save the assistant's answer into memory
    st.session_state.messages.append({"role": "assistant", "content": ai_response})