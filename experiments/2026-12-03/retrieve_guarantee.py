"""2026-12-03. Retrieval only (no generation): which chunks come back for the guarantee question,
and do they contain the answer (2 years)? Written by Claude (AI assistant) for docs/error_analysis.md."""
import chromadb
import requests

client = chromadb.PersistentClient(path="/home/grassinf/EU-RAG-proj/chroma_db")
collection = client.get_collection(name="eu_consumer_rights", embedding_function=None)

for lang, q in [("en", "how many years does the legal guarantee last?"),
                ("pt", "quantos anos dura a garantia legal?")]:
    vec = requests.post("http://localhost:11434/api/embed",
                        json={"model": "bge-m3", "input": q}).json()["embeddings"][0]
    r = collection.query(query_embeddings=[vec], n_results=3, where={"lang": lang})
    print("=" * 80)
    print(q)
    for i, d, doc in zip(r["ids"][0], r["distances"][0], r["documents"][0]):
        print(f"\n--- {i}  distance {d:.4f}\n{doc}")
