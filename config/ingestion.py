import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from config.llm import get_embeddings
from config.settings import settings

def ingest_document(file_path: str):
    """
    Implements the Data Ingestion Pipeline.
    Processes PDFs with metadata for Source Citations.
    """
    print(f"--- Starting Ingestion for: {file_path} ---")
    
    # 1. Load (Node 2 in your diagram)
    loader = PyPDFLoader(file_path)
    data = loader.load()

    # 2. Processing: Chunking & Metadata Tagging (Node 4)
    # Using overlap to support the 'Sentence-Window' feel
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=250,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(data)

    # 3. Indexing Layer (Node 5)
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=settings.CHROMA_DB_PATH
    )
    
    print(f"--- Ingestion Complete: {len(chunks)} chunks stored ---")
    return True