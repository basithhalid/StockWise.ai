"""
src/backend/rag.py
ChromaDB Vector Store for indexing & querying supplier wholesale policies, credit terms, and delivery rules.
"""

from typing import List, Dict, Any
import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "supplier_policies"


class SupplierRAG:
    def __init__(self, persist_dir: str = CHROMA_DIR):
        self.client = chromadb.PersistentClient(path=persist_dir)
        # Uses standard default lightweight embedding function
        self.emb_fn = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.emb_fn
        )

    def index_supplier_documents(self, documents: List[Dict[str, str]]):
        """
        Indexes text chunks from supplier PDFs or policy notices.
        documents = [{"id": "doc1", "text": "...", "supplier_id": "SUP-01"}]
        """
        if not documents:
            return

        ids = [doc["id"] for doc in documents]
        texts = [doc["text"] for doc in documents]
        metadatas = [{"supplier_id": doc.get("supplier_id", "UNKNOWN")} for doc in documents]

        self.collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )

    def query_terms(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves relevant supplier delivery terms, MOQs, and volume discounts.
        """
        try:
            if self.collection.count() == 0:
                return []
            results = self.collection.query(
                query_texts=[query],
                n_results=min(top_k, self.collection.count())
            )

            extracted = []
            if results and results.get("documents") and results["documents"]:
                for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
                    extracted.append({
                        "content": doc,
                        "supplier_id": meta.get("supplier_id") if meta else "UNKNOWN",
                        "score": round(1.0 - dist, 3)
                    })
            return extracted
        except Exception:
            return []