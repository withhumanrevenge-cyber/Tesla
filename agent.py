import os
import json
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "Financial_detail_of_Tesla_2022"

_collection = None
_llm = None


def get_collection() -> chromadb.Collection:
    global _collection
    if _collection is None:
        ef = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)
    return _collection


def get_llm() -> ChatGroq:
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            model="qwen/qwen3.6-27b",
            temperature=0.1,
            max_tokens=4096,
        )
    return _llm


@tool
def semantic_search(query: str, n_results: int = 5) -> str:
    """Search the Tesla 10-K filing for passages semantically similar to the query.
    Use this for any factual question about Tesla's business, finances, risks, or operations."""
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=n_results)
    hits = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        hits.append(f"[Page {meta['page']} | {meta['section']}]\n{doc}")
    return "\n\n---\n\n".join(hits) if hits else "No relevant passages found."


@tool
def section_search(section_name: str, query: str = "", n_results: int = 5) -> str:
    """Search within a specific section of the 10-K filing.
    Valid sections: Business Overview, Risk Factors, Properties, Legal Proceedings,
    Financial Statements, MD&A, Market Risk, Controls & Procedures,
    Executive Compensation, Security Ownership, Exhibits.
    Use this when the user asks about a specific part of the filing."""
    collection = get_collection()
    where_filter = {"section": section_name}
    if query:
        results = collection.query(
            query_texts=[query], n_results=n_results, where=where_filter
        )
    else:
        results = collection.get(where=where_filter, limit=n_results)
        results = {
            "documents": [results["documents"]],
            "metadatas": [results["metadatas"]],
        }
    hits = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        hits.append(f"[Page {meta['page']} | {meta['section']}]\n{doc}")
    return "\n\n---\n\n".join(hits) if hits else f"No results in section '{section_name}'."


@tool
def financial_lookup(metric: str) -> str:
    """Look up specific financial metrics, figures, or numbers from Tesla's 10-K.
    Examples: revenue, net income, total assets, cash, deliveries, gross margin.
    Use this when the user asks about specific numbers or financial data."""
    collection = get_collection()
    queries = [
        metric,
        f"{metric} total amount",
        f"{metric} fiscal year 2022",
    ]
    all_hits = []
    seen = set()
    for q in queries:
        results = collection.query(query_texts=[q], n_results=3)
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            key = doc[:100]
            if key not in seen:
                seen.add(key)
                all_hits.append(f"[Page {meta['page']} | {meta['section']}]\n{doc}")
    return "\n\n---\n\n".join(all_hits[:6]) if all_hits else "No financial data found for that metric."


@tool
def compare_topics(topic_a: str, topic_b: str) -> str:
    """Retrieve passages about two different topics so they can be compared.
    Use this when the user wants to compare aspects of Tesla's business,
    e.g., 'compare automotive vs energy segment'."""
    collection = get_collection()
    results_a = collection.query(query_texts=[topic_a], n_results=3)
    results_b = collection.query(query_texts=[topic_b], n_results=3)

    output = f"=== {topic_a.upper()} ===\n"
    for doc, meta in zip(results_a["documents"][0], results_a["metadatas"][0]):
        output += f"[Page {meta['page']}] {doc}\n\n"

    output += f"\n=== {topic_b.upper()} ===\n"
    for doc, meta in zip(results_b["documents"][0], results_b["metadatas"][0]):
        output += f"[Page {meta['page']}] {doc}\n\n"

    return output


@tool
def page_lookup(page_number: int) -> str:
    """Retrieve all indexed content from a specific page number of the filing.
    Use when the user references a specific page."""
    collection = get_collection()
    results = collection.get(where={"page": page_number})
    if not results["documents"]:
        return f"No content found for page {page_number}."
    chunks = sorted(zip(results["documents"], results["metadatas"]),
                    key=lambda x: x[1].get("chunk_index", 0) if "chunk_index" in x[1] else 0)
    output = f"=== Page {page_number} ===\n"
    for doc, meta in chunks:
        output += f"[{meta['section']}] {doc}\n\n"
    return output


@tool
def collection_stats() -> str:
    """Get statistics about the indexed Tesla 10-K document.
    Returns total chunks, sections available, and page range."""
    collection = get_collection()
    total = collection.count()
    sample = collection.get(limit=total, include=["metadatas"])
    sections = set()
    pages = set()
    for meta in sample["metadatas"]:
        sections.add(meta.get("section", "Unknown"))
        pages.add(meta.get("page", 0))
    return json.dumps({
        "total_chunks": total,
        "sections": sorted(sections),
        "page_range": f"{min(pages)}-{max(pages)}",
        "total_pages_indexed": len(pages),
    }, indent=2)


TOOLS = [semantic_search, section_search, financial_lookup, compare_topics, page_lookup, collection_stats]

SYSTEM_PROMPT = """You are an expert financial analyst agent with access to Tesla's 2022 Annual Report (10-K filing, SEC).

Your job is to answer questions accurately using ONLY the information retrieved from the document.
You have several tools at your disposal — choose the right one(s) based on the question:

- semantic_search: General questions about any topic in the filing
- section_search: When the question targets a specific 10-K section (Risk Factors, MD&A, etc.)
- financial_lookup: For specific numbers, metrics, or financial figures
- compare_topics: When comparing two aspects of the business
- page_lookup: When a specific page is referenced
- collection_stats: To understand what's in the document

RULES:
1. Always cite page numbers when providing information.
2. If the retrieved context doesn't contain the answer, say so clearly.
3. For financial figures, present them precisely as stated in the filing.
4. You may call multiple tools to build a complete answer.
5. When uncertain, use multiple search strategies before concluding something isn't there.
6. Present analysis in a structured, professional format.
7. Distinguish between direct quotes and your interpretation."""


def create_agent():
    llm = get_llm()
    return llm.bind_tools(TOOLS)


def run_agent_turn(agent, messages: list) -> tuple[str, list]:
    response = agent.invoke(messages)
    messages.append(response)

    max_iterations = 8
    iteration = 0

    while response.tool_calls and iteration < max_iterations:
        iteration += 1
        for tc in response.tool_calls:
            tool_map = {t.name: t for t in TOOLS}
            selected = tool_map.get(tc["name"])
            if selected:
                result = selected.invoke(tc["args"])
            else:
                result = f"Unknown tool: {tc['name']}"

            from langchain_core.messages import ToolMessage
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        response = agent.invoke(messages)
        messages.append(response)

    return response.content, messages


def chat(user_input: str, history: list) -> tuple[str, list]:
    if not history:
        history = [SystemMessage(content=SYSTEM_PROMPT)]

    history.append(HumanMessage(content=user_input))
    agent = create_agent()
    answer, history = run_agent_turn(agent, history)
    return answer, history


if __name__ == "__main__":
    print("Tesla 10-K Agentic RAG — type 'quit' to exit\n")
    history = []
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        answer, history = chat(q, history)
        print(f"\nAgent: {answer}")
