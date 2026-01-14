# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma

# def search_pdf(query_text):
#     # 1. Load the same embedding model we used for ingestion
#     embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#     # 2. Load the existing database from the local folder
#     vectorstore = Chroma(
#         persist_directory="./db_storage", 
#         embedding_function=embeddings
#     )

#     # 3. Perform a "Similarity Search"
#     # k=3 means "find the top 3 most relevant chunks"
#     print(f"\n--- Searching for: '{query_text}' ---")
#     results = vectorstore.similarity_search(query_text, k=3)

#     # 4. Display what we found
#     for i, doc in enumerate(results):
#         print(f"\nResult #{i+1}:")
#         print(f"Content: {doc.page_content[:200]}...") # Print first 200 chars
#         print(f"Metadata: {doc.metadata}")

# if __name__ == "__main__":
#     user_query = input("What would you like to know from the PDF? ")
#     search_pdf(user_query)


from langchain_chroma import Chroma
from config.llm import get_embeddings

db = Chroma(persist_directory="./db_storage", embedding_function=get_embeddings())
# Manually search for the word '2025'
results = db.similarity_search("2025", k=5)
for i, res in enumerate(results):
    print(f"Result {i}: {res.page_content[:300]}")