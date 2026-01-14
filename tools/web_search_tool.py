from langchain.tools import tool
from config.llm import get_web_search_tool

@tool
def web_search(query: str):
    """
    Search the web for specific information about Al Meezan 
    investments, funds, or financial data. Use this tool when the user asks 
    general or open-ended questions about the web.
    """
    # Run Tavily Search
    docs = get_web_search_tool().invoke({"query": query})
    web_results = "\n".join([d["content"] for d in docs.get("results", [])])
    return f"Retrieved results from web search:\n{web_results}"