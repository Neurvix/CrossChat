import os
import requests
from bs4 import BeautifulSoup
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

# Configuration constants
DATA_FOLDER = "./data"
CHROMA_PATH = "./chroma_db"
WEBSITE_URL = "https://www.crosscountry.in/"

def gather_all_knowledge():
    """Gathers text from both offline PDFs and the online website portal."""
    all_documents = []
    
    # --- PHASE 1: SCRAPE WEBSITE ---
    print(f"1. Scraping latest data from {WEBSITE_URL}...")
    try:
        response = requests.get(WEBSITE_URL, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, "html.parser")
            clean_text = soup.get_text(separator="\n")
            lines = [line.strip() for line in clean_text.splitlines() if line.strip()]
            web_content = "\n".join(lines)
            
            # Wrap the raw text inside a LangChain Document object
            web_doc = Document(
                page_content=web_content, 
                metadata={"source": WEBSITE_URL}
            )
            all_documents.append(web_doc)
            print("   -> Web content successfully scraped!")
    except Exception as e:
        print(f"   -> Warning: Could not scrape website due to: {e}. Moving forward with PDFs only.")

    # --- PHASE 2: SHRED LOCAL PDFs ---
    print(f"2. Scanning for PDFs inside '{DATA_FOLDER}'...")
    if os.path.exists(DATA_FOLDER):
        pdf_files = [f for f in os.listdir(DATA_FOLDER) if f.lower().endswith('.pdf')]
        print(f"   -> Found {len(pdf_files)} PDF file(s) to process.")
        
        for file_name in pdf_files:
            file_path = os.path.join(DATA_FOLDER, file_name)
            print(f"   -> Shredding and reading: {file_name}...")
            try:
                loader = PyPDFLoader(file_path)
                pdf_pages = loader.load()
                all_documents.extend(pdf_pages)
            except Exception as e:
                print(f"      -> Error reading {file_name}: {e}")
    else:
        print(f"   -> Warning: '{DATA_FOLDER}' directory not found!")

    return all_documents


def main():
    print("==================================================")
    print("        WELCOME TO THE CROSSCHAT BUILDER          ")
    print("==================================================\n")

    # Step A: Collect data ingredients
    raw_docs = gather_all_knowledge()
    if not raw_docs:
        print("\nError: No knowledge sources found! Add PDFs or check your internet connection.")
        return

    # Step B: Chop data into chunks
    print("\n3. Chopping knowledge into bite-sized paragraphs...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=75)
    chunks = text_splitter.split_documents(raw_docs)
    print(f"   -> Created {len(chunks)} total text chunks.")

    # Step C: Setup vector engine & Filing Cabinet
    print("\n4. Translating text into math vectors via Ollama...")
    embedding_engine = OllamaEmbeddings(model="nomic-embed-text")
    
    print(f"5. Saving vectors securely inside '{CHROMA_PATH}'...")
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_engine,
        persist_directory=CHROMA_PATH
    )
    
    # Step D: Initialize the local Llama brain
    print("\n6. Awakening Llama 3.2 model...")
    llm_brain = OllamaLLM(model="llama3.2:3b")
    
    # Step E: Establish strict rule boundaries for conversational output
    prompt_template = ChatPromptTemplate.from_template(
        """You are CrossChat, an intelligent AI assistant built to support Cross Country workflows.
        Answer the user's question accurately using ONLY the provided text context below.
        If the answer cannot be found in the context, politely respond with:
        'I am sorry, but that information is not available in my uploaded documents or website data.'
         Do not make things up.
        
        Context:
        {context}
        
        Question: {question}
        CrossChat Answer:"""
    )

    print("\n==================================================")
    print("       CROSSCHAT IS ONLINE & READY TO TALK!       ")
    print("         (Type 'exit' or 'quit' to stop)          ")
    print("==================================================\n")

    # Step F: Continuous loop for conversation
    while True:
        user_query = input("\nYou: ")
        
        # Check if the user wants to leave the application
        if user_query.strip().lower() in ['exit', 'quit']:
            print("Goodbye! Thank you for chatting with CrossChat.")
            break
            
        if not user_query.strip():
            continue
            
        print("Searching database and thinking...")
        
        # 1. Fetch the 3 closest text paragraphs matching the user's question
        matching_snippets = vector_db.similarity_search(user_query, k=3)
        
        # 2. Extract and concatenate the text from those snippets
        combined_context = "\n\n".join([doc.page_content for doc in matching_snippets])
        
        # 3. Format everything beautifully into our rule set
        final_prompt = prompt_template.format(
            context=combined_context,
            question=user_query
        )
        
        # 4. Generate the response
        reply = llm_brain.invoke(final_prompt)
        
        print(f"\nCrossChat: {reply}")
        print("-" * 30)

if __name__ == "__main__":
    main()