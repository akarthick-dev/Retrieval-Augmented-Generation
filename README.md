# Retrieval-Augmented Generation (RAG) Pipeline

This repository contains a professional, production-ready Retrieval-Augmented Generation (RAG) pipeline built with Python and LangChain. It efficiently retrieves relevant contexts from a local text document and uses an LLM to answer questions strictly based on that context.

## Features
- **Object-Oriented Design**: Encapsulates all components within a reusable `RAGPipeline` class.
- **Advanced Retrieval**: Utilizes a base vector retriever alongside `FlashrankRerank` inside a `ContextualCompressionRetriever` for highly accurate context retrieval.
- **Strict Hallucination Prevention**: Uses targeted prompt engineering (`SystemMessage`) to ensure the LLM only answers using provided context.
- **Efficient Ingestion**: Prevents duplicate ingestion by checking if the vector database (`ChromaDB`) is already populated.
- **Secure Configuration**: Uses `python-dotenv` to securely load API keys from environment variables.
- **Professional Logging**: Uses Python's native `logging` module to provide detailed, timestamped execution logs.

## Prerequisites
- Python 3.9+
- An API Key from Groq.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/akarthick-dev/Retrieval-Augmented-Generation.git
   cd Retrieval-Augmented-Generation
   ```

2. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. Install the required dependencies:
   ```bash
   pip install langchain langchain-core langchain-community langchain-groq langchain-huggingface langchain-chroma langchain-text-splitters flashrank python-dotenv sentence-transformers
   ```

4. Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_api_key_here
   ```

## Usage

1. Add your text file to the project directory. The script defaults to looking for a file named `sample.txt`.

2. Run the pipeline:
   ```bash
   python rag.py
   ```

3. The script will automatically:
   - Ingest `sample.txt` into a local Chroma vector database (`./chroma_db`).
   - Search the database for the hardcoded query ("What is the main topic of the text?").
   - Output the relevant context snippets and the final AI-generated response.

## Architecture
- **LLM**: `llama-3.1-8b-instant` (via Groq)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (via HuggingFace)
- **Vector Database**: `Chroma`
- **Reranker**: `Flashrank`
