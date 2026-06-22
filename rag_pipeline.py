import os
from typing import List, Dict

from langchain.text_splitter import RecursiveCharacterTextSplitter
try:
    from google import genai
except Exception:
    genai = None

try:
    import chromadb
    from chromadb.config import Settings
except Exception:
    chromadb = None

from . import config


class LocalRAGPipeline:
    def __init__(self, db_dir: str = None):
        self.db_dir = db_dir or config.CHROMA_DB_DIR
        self.client = None
        self.collection = None
        if genai:
            self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""))
        if chromadb:
            # persistent client
            self.chroma_client = chromadb.PersistentClient(path=self.db_dir)
            self.collection = self.chroma_client.get_or_create_collection(name="support_kb")

    def get_embedding(self, text: str) -> List[float]:
        if self.client:
            resp = self.client.models.embed_content(model=config.EMBEDDING_MODEL, contents=text)
            return resp.embeddings[0].values
        # fallback: return a trivial vector (not useful for real similarity)
        return [float(len(text) % 100)]

    def ingest_document(self, doc_name: str, content: str):
        splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
        chunks = splitter.split_text(content)

        if not self.collection:
            raise RuntimeError("chromadb not available or collection not initialized")

        ids, embeddings, docs, metas = [], [], [], []
        for idx, chunk in enumerate(chunks):
            emb = self.get_embedding(chunk)
            cid = f"{doc_name}_chunk_{idx}"
            ids.append(cid)
            embeddings.append(emb)
            docs.append(chunk)
            metas.append({"source": doc_name, "chunk_index": idx})

        self.collection.add(ids=ids, embeddings=embeddings, metadatas=metas, documents=docs)

    def retrieve_context(self, query: str, top_k: int = None) -> List[Dict]:
        top_k = top_k or config.TOP_K
        qv = self.get_embedding(query)
        if not self.collection:
            return []
        results = self.collection.query(query_embeddings=[qv], n_results=top_k)
        retrieved = []
        if results and results.get("documents"):
            for i in range(len(results["documents"][0])):
                text = results["documents"][0][i]
                meta = results["metadatas"][0][i]
                distance = results.get("distances", [[0]])[0][i] if results.get("distances") else 0.0
                retrieved.append({"text": text, "source": meta.get("source"), "score": 1.0 - distance})
        return retrieved


if __name__ == "__main__":
    # Quick sanity run to show usage
    p = LocalRAGPipeline()
    print("LocalRAGPipeline created. chromadb available:", chromadb is not None)
