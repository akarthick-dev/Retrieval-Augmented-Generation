import os
import logging
from typing import List, Generator

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

load_dotenv()


class RAGPipeline:
    """A production-ready Retrieval-Augmented Generation pipeline."""
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        """Initializes the RAG Pipeline with models and vector store configuration."""
        
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            logger.error("GROQ_API_KEY not found in environment variables. Please check your .env file.")
            raise ValueError("Missing GROQ_API_KEY environment variable.")
            
        logger.info("Initializing LLM...")
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=api_key,
            temperature=0.7,
        )
        
        logger.info("Initializing Embedding Model...")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.persist_directory = persist_directory
        self.vector_store = None
        
        if os.path.exists(self.persist_directory) and os.listdir(self.persist_directory):
            logger.info(f"Found existing ChromaDB at {self.persist_directory}. Loading it...")
            self.vector_store = Chroma(
                persist_directory=self.persist_directory, 
                embedding_function=self.embedding_model
            )
        else:
            logger.info("No existing vector database found. Ready for ingestion.")


    def ingest_text_file(self, filepath: str, chunk_size: int = 500, chunk_overlap: int = 50):
        """Reads a text file, splits it into chunks, and stores them in the vector database."""
        
        if self.vector_store is not None:
            logger.warning(f"Vector DB at {self.persist_directory} is already populated. Skipping ingestion to prevent duplicates.")
            return

        if not os.path.isfile(filepath):
            logger.error(f"Expected a file path, but got: {filepath}")
            raise FileNotFoundError(f"File not found: {filepath}")

        logger.info(f"Ingesting file: {filepath}")
        
        def read_lines() -> Generator[str, None, None]:
            with open(filepath, 'r', encoding='utf-8') as file:
                for line in file:
                    yield line.strip()

        full_text = "\n".join(list(read_lines()))
        
        logger.info("Splitting text into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_text(full_text)
        logger.info(f"Created {len(chunks)} chunks.")
        
        logger.info("Saving chunks to Chroma vector database...")
        self.vector_store = Chroma.from_texts(
            texts=chunks, 
            embedding=self.embedding_model, 
            persist_directory=self.persist_directory
        )
        logger.info("Ingestion complete.")


    def search(self, query: str, base_k: int = 15, top_n: int = 3) -> List[Document]:
        """
        Searches the vector database for the query.
        Uses a base vector retriever to get `base_k` documents, then reranks them to return `top_n`.
        """
        if self.vector_store is None:
            logger.error("Vector store is not initialized. Please run ingest_text_file first.")
            raise ValueError("Vector store is empty.")

        logger.info(f"Searching for: '{query}'")
        
        base_retriever = self.vector_store.as_retriever(search_kwargs={"k": base_k})
        
        reranker = FlashrankRerank(top_n=top_n)
        
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=reranker, 
            base_retriever=base_retriever
        )
        
        results = compression_retriever.invoke(query)
        logger.info(f"Retrieved {len(results)} highly relevant contexts.")
        
        return results


    def generate_answer(self, query: str, contexts: List[Document]) -> str:
        """Uses the LLM to answer the user's query based strictly on the provided contexts."""
        
        if not contexts:
            return "I cannot answer this based on the provided data (No contexts found)."
            
        logger.info("Generating final answer using LLM...")
        
        format_str = "\n\n".join([f"[Context {i+1}]: {doc.page_content}" for i, doc in enumerate(contexts)])
        
        system_prompt = (
            "You are a factual AI Assistant.\n"
            "Answer the user's question using ONLY the provided context below.\n"
            "Rules:\n"
            "- Do NOT use your own outside knowledge.\n"
            "- Do NOT invent facts.\n"
            "- If the answer isn't in the context, say 'I cannot answer this based on the provided data.'\n\n"
            f"--- CONTEXT BLOCK ---\n{format_str}\n-----------------"
        )
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]
        
        response = self.llm.invoke(messages)
        return response.content


if __name__ == "__main__":
    file_to_ingest = "sample.txt"
    if not os.path.exists(file_to_ingest) and os.path.exists("smaple.txt"):
        file_to_ingest = "smaple.txt"
        
    rag = RAGPipeline()
    
    rag.ingest_text_file(filepath=file_to_ingest)
    
    question = "What is the main topic of the text?"
    retrieved_docs = rag.search(query=question, base_k=15, top_n=3)
    
    for i, doc in enumerate(retrieved_docs):
        logger.info(f"Top {i+1} Context snippet: {doc.page_content[:100]}...")
        
    answer = rag.generate_answer(query=question, contexts=retrieved_docs)
    
    print("\n" + "="*50)
    print("QUESTION: ", question)
    print("AI RESPONSE:\n", answer)
    print("="*50 + "\n")
