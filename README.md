# CrossChat 🚀

An intelligent, fully local Retrieval-Augmented Generation (RAG) chatbot interface that allows you to have private conversations with your local PDF documents and live corporate web data.

---

## 🧠 Architecture Overview

CrossChat is split cleanly into a functional data framework and a sleek visual wrapper:
* **Backend:** Built using **LangChain** and **PyPDFLoader** to parse files, chunked with semantic overlaps, and stored mathematically using **ChromaDB**. Powered locally by **Ollama** running the `llama3.2:3b` LLM and `nomic-embed-text` embeddings.
* **Frontend:** Built completely in Python using **Streamlit** to handle conversational session state memory and interactive chat bubbles.

---

## 🛠️ Tech Stack & Ingredients

* **Core Framework:** LangChain
* **LLM Engine:** Ollama (`llama3.2:3b`)
* **Embedding Model:** `nomic-embed-text`
* **Vector Database:** ChromaDB
* **UI Interface:** Streamlit
* **Web Scraping:** BeautifulSoup4 & Requests

---

## 🚀 How to Run It Locally

### 1. Prerequisites
Make sure you have [Ollama](https://ollama.com) installed on your Mac and the required models pulled:
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text