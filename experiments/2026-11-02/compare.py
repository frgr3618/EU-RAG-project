# RECREATED 2026-11-02 from the conversation. The original went missing from the
# scratchpad before it could be saved (cause unknown). Same code as the run.
import json
import re

import chromadb
import requests

RUNS = 5
OUT = "/home/grassinf/EU-RAG-proj/experiments/2026-11-02"
QUESTIONS = {
    "en": "within how many days must the trader deliver?",
    "pt": "em quantos dias deve o vendedor efetuar a entrega?",
}
FALLBACK = "If the answer is not in the context, say that you don't know.\n"

client = chromadb.PersistentClient(path="/home/grassinf/EU-RAG-proj/chroma_db")
collection = client.get_collection(name="eu_consumer_rights", embedding_function=None)
rows = []

for lang, query in QUESTIONS.items():
    vec = requests.post(
        "http://localhost:11434/api/embed", json={"model": "bge-m3", "input": query}
    ).json()["embeddings"][0]
    result = collection.query(query_embeddings=[vec], n_results=3, where={"lang": lang})
    context = "\n---\n".join(result["documents"][0])
    fact = "30 days" if lang == "en" else "30 dias"
    print(f"\n##### {lang.upper()}: {query}", flush=True)
    print("ids:", [(i, round(d, 4)) for i, d in zip(result["ids"][0], result["distances"][0])])
    for j, doc in enumerate(result["documents"][0]):
        print(f"chunk {j + 1} contains '{fact}':", fact in doc)

    for fallback in (True, False):
        prompt = (
            "Answer the question using only the context below.\n"
            + (FALLBACK if fallback else "")
            + "Answer in the same language as the question.\n\n"
            + f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        )
        print(f"\n--- {lang.upper()} | fallback line {'KEPT' if fallback else 'DELETED'} ---", flush=True)
        for run in range(1, RUNS + 1):
            data = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": "llama3.2:1b", "prompt": prompt, "stream": False},
            ).json()
            answer = data["response"]
            has_30 = bool(re.search(r"\b30\b|thirty|trinta", answer, re.I))
            print(f"run {run} [mentions 30: {has_30}] [{data.get('eval_count')} tokens]: {answer!r}", flush=True)
            rows.append({"lang": lang, "fallback": fallback, "run": run, "has_30": has_30, "answer": answer})

print("\n===== COUNT: runs mentioning 30, out of", RUNS, "=====")
for lang in QUESTIONS:
    for fallback in (True, False):
        n = sum(r["has_30"] for r in rows if r["lang"] == lang and r["fallback"] == fallback)
        print(f"{lang.upper()} | fallback {'KEPT' if fallback else 'DELETED'}: {n}/{RUNS}")

with open(f"{OUT}/compare_results.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
