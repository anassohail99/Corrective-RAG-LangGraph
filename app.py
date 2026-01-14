import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv


# 1. Load your API Keys (Put your OpenAI key in a .env file)
load_dotenv()


def ingest_pdf(file_path):
    print(f"--- Loading {file_path} ---")
    # 2. Load the PDF
    loader = PyPDFLoader(file_path)
    data = loader.load()

    # 3. Chunking: Breaking text into 1000-character pieces with a bit of overlap
    # Overlap ensures we don't cut a sentence in half without context
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, # Large enough for context
        chunk_overlap=200, # This creates the 'Window' effect
        add_start_index=True # Precise location tagging
    )
    chunks = text_splitter.split_documents(data)
    print(f"Created {len(chunks)} chunks from the document.")

    # 4. Create the Vector Store (This creates a local folder called 'db_storage')
    # This turns text into numbers (Embeddings) and saves them
    print("--- Embedding and Saving to Local DB (Using HuggingFace) ---")
    # This model runs locally on your computer for FREE
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./db_storage"
    )
    print("Success! Your PDF is now a searchable database.")
    return vectorstore

if __name__ == "__main__":
    ingest_pdf("./dataset/FMR-December-2025.pdf")
