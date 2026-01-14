import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    PROJECT_NAME: str = "VeriSearch"
    PROJECT_VERSION: str = "1.0.0"

    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY")
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set")

    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY")
    if not TAVILY_API_KEY:
        raise ValueError("TAVILY_API_KEY is not set")

    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    LLM_MODEL: str = "llama-3.1-8b-instant"
    CHROMA_DB_PATH: str = "./db_storage"

settings = Settings()