import chromadb
from chromadb.utils import embedding_functions
from triageiq.paths import CHROMA_DIR
client = chromadb.PersistentClient(path=str(CHROMA_DIR))
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client.get_collection(name="support_kb", embedding_function=ef)

def retrieve(text, k=3):
    res = collection.query(query_texts=[text], n_results=k)
    out = []
    for i in range(len(res["ids"][0])):
        out.append({
            "id": res["ids"][0][i],
            "title": res["metadatas"][0][i]["title"],
            "distance": round(res["distances"][0][i], 4),
        })
    return out


if __name__ == "__main__":
    ticket = "My VPN keeps disconnecting every few minutes"
    for r in retrieve(ticket):
        print(r)