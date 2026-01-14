from langchain_core.messages import HumanMessage, SystemMessage
from config.llm import get_llm

def create_agent_node(tools):
    llm = get_llm()
    # This allows the LLM to decide when to call the PDF search
    llm_with_tools = llm.bind_tools(tools)
    
    def agent(state):
        messages = state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    return agent

def create_rewrite_node():
    llm = get_llm()
    def rewrite(state):
        messages = state["messages"]
        # Use the first message (original user question) to rewrite
        question = messages[0].content
        prompt = f"Rewrite this for better search retrieval: {question}. Return only the query."
        response = llm.invoke([SystemMessage(content=prompt)])
        # We send back a HumanMessage so the agent treats it as a fresh search
        current_step = state.get("loop_step", 0)
        return {"messages": [HumanMessage(content=response.content)], "loop_step": current_step + 1}
    return rewrite

def create_generate_node():
    llm = get_llm()
    def generate(state):
        messages = state["messages"]
        # Context is usually found in the tool output message
        context = next((msg.content for msg in reversed(messages) if hasattr(msg, 'content')), "")
        prompt = f"Use this context: {context}\n\nTo answer: {messages[0].content}"
        response = llm.invoke([SystemMessage(content=prompt)])
        return {"messages": [response]}
    return generate