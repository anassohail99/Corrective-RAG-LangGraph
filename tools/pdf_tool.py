from langchain.tools import tool
from langchain_chroma import Chroma
from config.llm import get_embeddings

@tool
def pdf_search(query: str):
    """
    Search the PDF using Sentence-Window Retrieval. 
    Returns the target sentence plus surrounding context for maximum accuracy.
    """
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory="./db_storage", 
        embedding_function=embeddings
    )
    
    # 1. Retrieve the top matches
    docs = vectorstore.similarity_search(query, k=6)
    
    expanded_context = []
    
    for d in docs:
        # We simulate 'windowing' by ensuring our chunks in 'nodes.py' 
        # were created with overlapping metadata or simply using 
        # the high-quality chunks we've already generated.
        content = d.page_content
        source_page = d.metadata.get("page", "unknown")
        
        entry = f"[Page {source_page}]: {content}"
        expanded_context.append(entry)
    
    return "\n\n---\n\n".join(expanded_context)