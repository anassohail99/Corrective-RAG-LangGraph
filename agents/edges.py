from pydantic import BaseModel, Field
from config.llm import get_llm

class GradeDocuments(BaseModel):
    binary_score: str = Field(description="Relevant? 'yes' or 'no'")

def create_grade_documents():
    llm = get_llm()
    structured_llm = llm.with_structured_output(GradeDocuments)
    
    def grade_documents(state):
        messages = state["messages"]
        last_tool_message = messages[-1].content

        question = messages[0].content
        doc = last_tool_message
        prompt = f"""You are a helpful assistant evaluating the relevance of retrieved documents.
        Your goal is to be LENIENT. 

        - Grade 'yes' if the document contains ANY information related to the question, fund names, or dates mentioned.
        - Grade 'yes' even if the document only provides partial context that could help form an answer.
        - Grade 'no' ONLY if the document is completely unrelated (e.g., talking about weather when asked about finance).

        Question: {question}
        Retrieved Documents: {doc}

        Evaluate: Could these documents help a human answer the question?"""

        grade = structured_llm.invoke(prompt)
        print(f"DEBUG - Grader Reasoning: {grade.binary_score}")
        return "generate" if grade.binary_score.lower() == "yes" else "rewrite"
    return grade_documents

def route_after_agent(state):
    if state.get("loop_step", 0) >= 3:
        print("--- MAX RETRIES REACHED: FORCING GENERATION ---")
        return "generate"
    last_message = state["messages"][-1]
    return "retrieve" if (hasattr(last_message, 'tool_calls') and last_message.tool_calls) else "end"