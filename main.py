# import os
# from dotenv import load_dotenv
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_chroma import Chroma 
# from langchain_groq import ChatGroq
# from langchain_core.prompts import ChatPromptTemplate
# # from langchain_community.tools.tavily_search import TavilySearchResults
# from langchain_tavily import TavilySearch

# from typing import List, TypedDict
# from langgraph.graph import StateGraph, START, END

# load_dotenv()

# # Initialize Tools
# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)
# web_search_tool = TavilySearch(max_results=3)
# def run_verisearch():
#     vectorstore = Chroma(persist_directory="./db_storage", embedding_function=embeddings)
    
#     query = input("\nAsk VeriSearch: ")

#     # 1. RETRIEVAL
#     docs = vectorstore.similarity_search(query, k=3)
#     context_text = "\n\n".join([d.page_content for d in docs])

#     # 2. GRADING (The "Self-Correction" Layer)
#     print("--- Grading Documents for Relevance ---")
#     grader_prompt = f"""
#     You are a grader assessing relevance of a retrieved document to a user question. 
#     If the document contains keywords or semantic meaning related to the user question, grade it as relevant. 
#     Give a binary score 'yes' or 'no' to indicate whether the document is relevant.
    
#     Question: {query}
#     Context: {context_text}
    
#     Answer only with 'yes' or 'no':"""
    
#     grade = llm.invoke(grader_prompt).content.strip().lower()

#     # 3. DECISION & GENERATION
#     if "yes" in grade:
#         print("--- Result: Relevant (Using PDF) ---")
#         source = "Internal PDF"
#     else:
#         print("--- Result: Not Relevant (Triggering Web Search) ---")
#         web_results = web_search_tool.invoke({"query": query})
#         context_text = "\n\n".join([result["content"] for result in web_results.get("results", [])])
#         source = "Live Web Search (Tavily)"

#     # 4. FINAL ANSWER
#     template = """
#     Answer the question based ONLY on the provided context. 
#     Mention the source of your information at the end.

#     Context: {context}
#     Question: {question}
#     """
#     prompt = ChatPromptTemplate.from_template(template)
#     chain = prompt | llm
#     response = chain.invoke({"context": context_text, "question": query})

#     print(f"\nAI Response ({source}):\n{response.content}")

# if __name__ == "__main__":
#     run_verisearch()


from agents.graph import build_graph
from tools.pdf_tool import pdf_search
from tools.web_search_tool import web_search
from langchain_core.messages import HumanMessage

def main():
    # 1. Define the list of tools the agent can use
    tools = [pdf_search, web_search]
    
    # 2. Build the graph using your factory
    app = build_graph(tools)
    
    print("--- VeriSearch AI Agent Active ---")
    user_query = input("Ask a question about your PDF: ")
    
    # 3. Initialize state with the first message
    initial_state = {
        "messages": [HumanMessage(content=user_query)]
    }
    
    # 4. Invoke the graph to get the final state
    print("\n--- Processing ---")
    final_state = app.invoke(initial_state)
    
    # 5. Extract and display the final response
    print("\n--- FINAL ANSWER ---")
    if final_state.get("messages"):
        print(final_state["messages"][-1].content)
    else:
        print("No response generated")

if __name__ == "__main__":
    main()