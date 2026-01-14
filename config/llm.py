from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from config.settings import settings

embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
vectorstore = Chroma(persist_directory=settings.CHROMA_DB_PATH, embedding_function=embeddings)
llm = ChatGroq(model_name=settings.LLM_MODEL, temperature=0)
web_search_tool = TavilySearch(max_results=3)

def get_embeddings():
    return HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)

def get_vectorstore():
    return Chroma(persist_directory=settings.CHROMA_DB_PATH, embedding_function=embeddings)

def get_llm():
    return ChatGroq(model_name=settings.LLM_MODEL, temperature=0)

def get_web_search_tool():
    return TavilySearch(max_results=3)

def get_retriever():
    return vectorstore.as_retriever(search_kwargs={"k": 6})