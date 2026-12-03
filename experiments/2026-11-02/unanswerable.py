import json

import chromadb
import requests

RUNS = 5
OUT = "/home/grassinf/EU-RAG-proj/experiments/2026-11-02"
QUESTIONS = [
    ("off-topic", "en", "what is the capital of Portugal?"),
    ("off-topic", "pt", "qual é a capital de Portugal?"),
    ("on-topic, not on page", "en", "how much money must the trader pay me as a fine if delivery is late?"),
    ("on-topic, not on page", "pt", "quanto dinheiro deve o vendedor pagar-me de multa se a entrega atrasar?"),
    ("on-topic, not on page", "en", "what phone number do I call to complain about a trader?"),
    ("on-topic, not on page", "pt", "para que número de telefone devo ligar para apresentar uma queixa contra um vendedor?"),
]

client = chromadb.PersistentClient(path="/home/grassinf/EU-RAG-proj/chroma_db")
collection = client.get_collection(name="eu_consumer_rights", embedding_function=None)
rows = []

for kind, lang, query in QUESTIONS:
    vec = requests.post(
        "http://localhost:11434/api/embed", json={"model": "bge-m3", "input": query}
    ).json()["embeddings"][0]
    result = collection.query(query_embeddings=[vec], n_results=3, where={"lang": lang})
    context = "\n---\n".join(result["documents"][0])
    # Same prompt as rag.py with the fallback line deleted
    prompt = (
        "Answer the question using only the context below.\n"
        "Answer in the same language as the question.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )
    print(f"\n##### [{kind}] {lang.upper()}: {query}", flush=True)
    print("ids:", [(i, round(d, 4)) for i, d in zip(result["ids"][0], result["distances"][0])], flush=True)
    for run in range(1, RUNS + 1):
        data = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "llama3.2:1b", "prompt": prompt, "stream": False},
        ).json()
        answer = data["response"]
        print(f"run {run} [{data.get('eval_count')} tokens]: {answer!r}", flush=True)
        rows.append({"kind": kind, "lang": lang, "query": query, "run": run, "answer": answer})
    with open(f"{OUT}/unanswerable_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

print("\nDONE", flush=True)
