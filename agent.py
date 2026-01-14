import os
from typing import List, TypedDict
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
# from langchain_community.tools.tavily_search import TavilySearchResults
# LangChain & LangGraph Imports
from langchain_core.prompts import ChatPromptTemplate
from langchain_tavily import TavilySearch


from langgraph.graph import StateGraph, START, END

load_dotenv()

# 1. SETUP TOOLS & MODELS
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./db_storage", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)
web_search_tool = TavilySearch(max_results=3)

# 2. DEFINE THE GRAPH STATE
class GraphState(TypedDict):
    question: str
    generation: str
    web_search: bool
    documents: List[str]

# 3. DEFINE THE NODES (Functions)
def retrieve(state):
    print("--- NODE: RETRIEVING FROM PDF ---")
    question = state["question"]
    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}

def grade_documents(state):
    print("--- NODE: GRADING RELEVANCE ---")
    question = state["question"]
    documents = state["documents"]
    
    filtered_docs = []
    web_search = False
    
    # Simple Grading Logic
    grader_prompt = """You are a grader assessing relevance of a retrieved document to a user question. 
    If the document contains keywords or semantic meaning related to the user question, grade it as relevant. 
    Give a binary score 'yes' or 'no' to indicate whether the document is relevant."""
    
    for d in documents:
        prompt = f"{grader_prompt}\n\nQuestion: {question}\nDocument: {d.page_content}\nRelevant (yes/no):"
        res = llm.invoke(prompt).content.lower()
        if "yes" in res:
            filtered_docs.append(d)
        else:
            web_search = True  # If even one doc is irrelevant, we'll supplement with web
            
    return {"documents": filtered_docs, "question": question, "web_search": web_search}

def web_search(state):
    print("--- NODE: WEB SEARCH FALLBACK ---")
    question = state["question"]
    documents = state["documents"]
    
    # Run Tavily Search
    docs = web_search_tool.invoke({"query": question})
    web_results = "\n".join([d["content"] for d in docs.get("results", [])])
    documents.append(web_results)
    
    return {"documents": documents, "question": question}

def generate(state):
    print("--- NODE: GENERATING ANSWER ---")
    question = state["question"]
    documents = state["documents"]
    
    template = """Answer the question based ONLY on the provided context:
    {context}
    
    Question: {question}"""
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm
    
    response = chain.invoke({"context": documents, "question": question})
    return {"generation": response.content}

# 4. BUILD THE GRAPH (State Machine)
workflow = StateGraph(GraphState)

# Add Nodes
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", web_search)
workflow.add_node("generate", generate)

# Define Edges
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")

# Decide: Web Search or Generate?
workflow.add_conditional_edges(
    "grade_documents",
    lambda x: "web_search" if x["web_search"] else "generate",
    {"web_search": "web_search", "generate": "generate"}
)
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

# Compile
app = workflow.compile()

def save_graph_image(app):
    try:
        # This saves a PNG of your logic
        img_data = app.get_graph().draw_mermaid_png()
        with open("graph_architecture.png", "wb") as f:
            f.write(img_data)
        print("Architecture diagram saved as 'graph_architecture.png'")
    except Exception as e:
        # Fallback to a text-based ASCII version if tools aren't installed
        print(app.get_graph().draw_ascii())


# 5. RUN THE AGENT
if __name__ == "__main__":
    user_input = {"question": input("Ask VeriSearch: ")}
    for output in app.stream(user_input):
        for key, value in output.items():
            print(f"\nFinished Node: {key}")
    print(f"\nFINAL ANSWER:\n{value['generation']}")
    save_graph_image(app)
