import chromadb
from chromadb.utils import embedding_functions
from triageiq.retrieval.kb_articles import ARTICLES
from triageiq.paths import CHROMA_DIR
client = chromadb.PersistentClient(path=str(CHROMA_DIR))
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client.get_or_create_collection(name="support_kb", embedding_function=ef)

collection.upsert(
    ids=[a["id"] for a in ARTICLES],
    documents=[a["title"] + ". " + a["text"] for a in ARTICLES],
    metadatas=[{"title": a["title"], "queue": a["queue"]} for a in ARTICLES],
)

print("articles in collection:", collection.count())