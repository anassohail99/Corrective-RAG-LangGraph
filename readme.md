This README is designed to position you as an **AI Engineer** who understands system architecture, not just someone who can write a script. It uses industry keywords that recruiters and automated tracking systems (ATS) look for in 2026.

---

# VeriSearch AI: Agentic Corrective RAG (CRAG)

VeriSearch AI is a production-grade **Agentic Retrieval-Augmented Generation (RAG)** system designed to provide high-accuracy answers from complex financial documents. Built with **LangGraph**, it features a self-correcting logic loop that autonomously evaluates retrieval quality and decides whether to rewrite queries or supplement internal knowledge with live web data.

## Key Technical Features

- **Self-Corrective Loops (CRAG):** Implements an LLM-based "Grader" that assesses the relevance of retrieved document chunks before generating an answer.
- **Agentic Orchestration:** Powered by **LangGraph**, the system operates as a state machine, allowing for complex decision-making, cycles, and persistence.
- **Dynamic Query Transformation:** If initial retrieval fails, the "Rewriter" node reformulates the user query using LLM reasoning to improve semantic matching.
- **Hybrid Toolbelt:** The agent intelligently routes between an internal **ChromaDB** vector store and a live **Tavily Web Search** fallback.
- **Contextual Grounding & Citations:** Built-in safeguards to ensure answers are strictly grounded in provided context, complete with page-level source attribution.

## Tech Stack

- **Orchestration:** LangGraph (State Machine Architecture)
- **LLM:** Llama 3.1 (via Groq for ultra-low latency)
- **Vector Database:** ChromaDB (Local persistence)
- **Embeddings:** Hugging Face (`all-MiniLM-L6-v2`)
- **Web Search:** Tavily AI
- **Interface:** Streamlit

## Project Structure

```text
├── agents/
│   ├── graph.py        # Graph assembly & compilation logic
│   ├── nodes.py        # Node functions (Retrieve, Grade, Generate, Rewrite)
│   ├── edges.py        # Conditional routing & loop logic
│   └── state.py        # TypedDict definition for global graph state
├── config/
│   ├── ingestion.py    # PDF processing & metadata tagging pipeline
│   └── llm.py          # Model & Embedding initializers
├── tools/
│   ├── pdf_tool.py     # Custom vector search tool with windowing
│   └── web_tool.py     # Tavily search integration
├── ui.py               # Streamlit web interface with session state management
└── .env.example        # Template for environment variables

```

## Engineering Decisions & Optimizations

### 1. Handling "Stale" Context

In early iterations, the system struggled with time-sensitive data (e.g., 2025 financial projections). I implemented a **Conditional Routing** edge that triggers a web search if the internal document grader detects a temporal mismatch between the query and the retrieved context.

### 2. Preventing "Agent Thrashing"

To ensure cost-efficiency and performance, I implemented a **Recursion Limit (Max Retries)** within the state machine. This prevents infinite loops in the Rewrite-Retrieve cycle, forcing a fallback to generation after three failed attempts.

### 3. Sentence-Window Retrieval

To improve generation quality, I used a high-overlap chunking strategy. This ensures the LLM receives the sentences surrounding a "hit," providing necessary context that is often lost in traditional fixed-size chunking.

## Getting Started

### Prerequisites

- Python 3.10+
- Groq API Key
- Tavily API Key

### Installation

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/VeriSearchAI.git
cd VeriSearchAI

```

2. Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

```

3. Install dependencies:

```bash
pip install -r requirements.txt

```

4. Set up your `.env` file based on `.env.example`.

### Running the App

```bash
streamlit run ui.py

```
