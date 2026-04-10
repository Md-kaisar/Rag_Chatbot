"""
vector_store.py
---------------
Manages ChromaDB in-memory vector store.
Handles collection creation, ingestion, retrieval, and deletion.
"""

import chromadb
from chromadb.config import Settings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Singleton in-memory ChromaDB client
_client = None
_embeddings = None


def get_client() -> chromadb.Client:
    global _client
    if _client is None:
        _client = chromadb.Client(Settings(anonymized_telemetry=False))
    return _client


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def list_collections() -> list:
    """Return names of all existing collections."""
    client = get_client()
    return [col.name for col in client.list_collections()]


def ingest_documents(docs: list, collection_name: str) -> int:
    """
    Embed and insert documents into a named ChromaDB collection.
    Returns the number of chunks ingested.
    """
    client = get_client()
    embeddings = get_embeddings()

    # Get or create collection
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    texts = [doc.page_content for doc in docs]
    metadatas = [doc.metadata for doc in docs]
    vectors = embeddings.embed_documents(texts)

    ids = [f"{collection_name}_{i}" for i in range(len(texts))]
    collection.add(
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas,
        ids=ids,
    )
    return len(texts)


def query_collection(query: str, collection_name: str, top_k: int = 8) -> list:
    """
    Retrieve the top_k most relevant chunks from the collection.
    Returns a list of Document objects.
    """
    client = get_client()
    embeddings = get_embeddings()

    collection = client.get_collection(name=collection_name)
    query_vector = embeddings.embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    docs = []
    for text, meta in zip(results["documents"][0], results["metadatas"][0]):
        docs.append(Document(page_content=text, metadata=meta))
    return docs


def delete_collection(collection_name: str) -> bool:
    """Delete a collection by name. Returns True if successful."""
    client = get_client()
    try:
        client.delete_collection(name=collection_name)
        return True
    except Exception:
        return False


def collection_doc_count(collection_name: str) -> int:
    """Return number of chunks stored in a collection."""
    client = get_client()
    try:
        col = client.get_collection(name=collection_name)
        return col.count()
    except Exception:
        return 0