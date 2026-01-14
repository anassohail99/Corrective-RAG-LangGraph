import os
import streamlit as st
from agents.graph import build_graph
from tools.pdf_tool import pdf_search
from tools.web_search_tool import web_search
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(page_title="VeriSearch AI", page_icon="🔍", layout="wide")

st.title("VeriSearch: Enterprise Knowledge Agent")
st.markdown("---")

# --- SESSION STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_ingested" not in st.session_state:
    st.session_state.document_ingested = False

# --- SIDEBAR: DATA PIPELINE ---
with st.sidebar:
    st.header("Data Ingestion Pipeline")
    uploaded_file = st.file_uploader("Upload your PDF", type="pdf")
    
    # Process only if file is uploaded AND hasn't been ingested in this session
    if uploaded_file and not st.session_state.document_ingested:
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        with st.spinner("Indexing document for RAG..."):
            from config.ingestion import ingest_document
            success = ingest_document("temp.pdf")
            if success:
                st.session_state.document_ingested = True
                st.success("Knowledge Base Updated!")
                os.remove("temp.pdf")
    
    if st.button("Clear Chat & Reset"):
        st.session_state.messages = []
        st.session_state.document_ingested = False
        st.rerun()

# --- CHAT INTERFACE ---
# Display historical messages
for message in st.session_state.messages:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

# Handle new user input
if prompt := st.chat_input("Ask a question about the uploaded document..."):
    # Append to local history
    st.session_state.messages.append(HumanMessage(content=prompt))
    
    with st.chat_message("user"):
        st.markdown(prompt)

    # Trigger Agentic Workflow
    with st.chat_message("assistant"):
        with st.status("Agent is reasoning...", expanded=False) as status:
            tools = [pdf_search, web_search]
            app = build_graph(tools)
            
            # Pass full message history to the agent for context
            initial_state = {"messages": st.session_state.messages}
            
            # Stream nodes to UI for transparency
            final_output = ""
            for output in app.stream(initial_state):
                for key, value in output.items():
                    st.write(f"✔️ Finished: **{key}**")
                    # Capture the content from the last node in the stream
                    if "messages" in value:
                        final_output = value["messages"][-1].content
            
            status.update(label="Response Generated!", state="complete")
            
        st.markdown(final_output)
        st.session_state.messages.append(AIMessage(content=final_output))