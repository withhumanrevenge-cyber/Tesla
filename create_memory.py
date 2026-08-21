import pymupdf
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = "./data/tesla_10k.pdf"
COLLECTION_NAME = "Financial_detail_of_Tesla_2022"
CHROMA_DIR = "./chroma_db"

CONTENT = {
    "Business Overview": ["item 1", "business"],
    "Risk Factors": ["item 1a", "risk factors"],
    "Properties": ["item 2", "properties"],
    "Legal Proceedings": ["item 3", "legal proceedings"],
    "Financial Statements": ["item 8", "financial statements", "consolidated"],
    "MD&A": ["item 7", "management's discussion", "management discussion"],
    "Market Risk": ["item 7a", "quantitative and qualitative"],
    "Controls & Procedures": ["item 9a", "controls and procedures"],
    "Executive Compensation": ["item 11", "executive compensation"],
    "Security Ownership": ["item 12", "security ownership"],
    "Exhibits": ["item 15", "exhibits"],
}


def load_pages(pdf_path: str) -> list[dict]:
    doc = pymupdf.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append({"page": i + 1, "text": text})
    doc.close()
    return pages


def detect_section(text: str) -> str:
    lower = text[:500].lower()
    for section, keywords in CONTENT.items():
        if any(kw in lower for kw in keywords):
            return section
    return "FoundNone"


def chunk_pages(pages: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=500,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = []
    for page_data in pages:
        page_num = page_data["page"]
        section = detect_section(page_data["text"])
        splits = splitter.split_text(page_data["text"])
        for i, text in enumerate(splits):
            chunks.append({
                "id": f"p{page_num}_c{i}",
                "text": text,
                "page": page_num,
                "section": section,
                "chunk_index": i,
            })
    return chunks


def build_vector_store(chunks: list[dict]) -> chromadb.Collection:
    embeddings = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embeddings,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 800
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[{"page": c["page"], "section": c["section"]} for c in batch],
        )

    return collection


def run_ingest():
    print(f"Extracting text from {PDF_PATH}...")
    pages = load_pages(PDF_PATH)
    print(f"Extracted {len(pages)} pages")

    print("Chunking documents...")
    chunks = chunk_pages(pages)
    print(f"Created {len(chunks)} chunks")

    print("Building vector store...")
    collection = build_vector_store(chunks)
    print(f"Indexed {collection.count()} chunks into ChromaDB")
    return collection


if __name__ == "__main__":
    run_ingest()
