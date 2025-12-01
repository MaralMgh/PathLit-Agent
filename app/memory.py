import sqlite3
import json, time
import numpy as np
import google.generativeai as genai
from ..config import DB_PATH, GOOGLE_API_KEY

genai.configure(api_key=GOOGLE_API_KEY)

# =========================
#   DATABASE INITIALIZATION
# =========================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS memory (
            query TEXT PRIMARY KEY,
            markdown TEXT,
            papers TEXT,
            genes TEXT,
            coverage REAL,
            embedding BLOB,
            timestamp REAL
        );
    """)
    conn.commit()
    conn.close()


# =========================
#   UTILITY FUNCTIONS
# =========================
def serialize(obj):
    return json.dumps(obj)

def deserialize(s):
    return json.loads(s) if s else None


# =========================
#   STORE ENTRY
# =========================
def store_memory(query: str, markdown: str, papers: list, genes: list, coverage: float):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # generate embedding vector from text query
    emb = genai.embed_content(model="text-embedding-004", content=query)["embedding"]
    emb_bytes = np.array(emb, dtype=np.float32).tobytes()

    c.execute("""
        INSERT OR REPLACE INTO memory (query, markdown, papers, genes, coverage, embedding, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (query,
         markdown,
         serialize(papers),
         serialize(genes),
         coverage,
         emb_bytes,
         time.time())
    )

    conn.commit()
    conn.close()
    print(f"🧠 Memory stored: {query}")


# =========================
#   SEMANTIC RECALL
# =========================
def recall_semantic(query: str, k=3):
    """Return top-k closest stored entries using cosine similarity on embeddings."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute("SELECT query, embedding FROM memory")
    rows = c.fetchall()
    conn.close()

    if not rows:
        return []

    qv = genai.embed_content(model="text-embedding-004", content=query)["embedding"]
    qv = np.array(qv, dtype=np.float32)

    scored = []
    for key, emb_blob in rows:
        vec = np.frombuffer(emb_blob, dtype=np.float32)
        sim = float(np.dot(qv, vec) / (np.linalg.norm(qv) * np.linalg.norm(vec)))
        scored.append((key, sim))

    return sorted(scored, key=lambda x: x[1], reverse=True)[:k]


# =========================
#   LOAD A STORED SUMMARY
# =========================
def load_summary(query):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT markdown, papers, genes, coverage FROM memory WHERE query=?", (query,))
    row = c.fetchone()
    conn.close()

    if not row:
        return None

    markdown, papers, genes, coverage = row
    return {
        "report_md": markdown,
        "papers": deserialize(papers),
        "genes": deserialize(genes),
        "coverage": coverage
    }
