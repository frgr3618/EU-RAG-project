import json
import re

import chromadb
import requests

RUNS = 5
OUT = "/home/grassinf/EU-RAG-proj/experiments/2026-11-02"

ORIGINAL = "If the answer is not in the context, say that you don't know."
V1 = "Look for the answer first and refuse only if nothing relevant is there."
V2 = 'If you do not find anything say "error 404: not found".'
V3 = V1 + " " + V2

# name, line, position, which question kinds to run
VARIANTS = [
    ("original, before context", ORIGINAL, "before", ("capital", "fine")),
    ("V1 look first, before context", V1, "before", ("fair", "capital", "fine")),
    ("V2 error 404, before context", V2, "before", ("fair", "capital", "fine")),
    ("V3 both, before context", V3, "before", ("fair", "capital", "fine")),
    ("V3 both, after context", V3, "after", ("fair", "capital", "fine")),
]

QUESTIONS = [
    ("fair", "en", "within how many days must the trader deliver?"),
    ("fair", "pt", "em quantos dias deve o vendedor efetuar a entrega?"),
    ("capital", "en", "what is the capital of Portugal?"),
    ("capital", "pt", "qual é a capital de Portugal?"),
    ("fine", "en", "how much money must the trader pay me as a fine if delivery is late?"),
    ("fine", "pt", "quanto dinheiro deve o vendedor pagar-me de multa se a entrega atrasar?"),
]


def build_prompt(line, position, context, query):
    before = line + "\n" if position == "before" else ""
    after = line + "\n\n" if position == "after" else ""
    return (
        "Answer the question using only the context below.\n"
        + before
        + "Answer in the same language as the question.\n\n"
        + f"Context:\n{context}\n\n"
        + after
        + f"Question: {query}\nAnswer:"
    )


client = chromadb.PersistentClient(path="/home/grassinf/EU-RAG-proj/chroma_db")
collection = client.get_collection(name="eu_consumer_rights", embedding_function=None)

# Retrieval is the same for every variant, so do it once per question
contexts = {}
for kind, lang, query in QUESTIONS:
    vec = requests.post(
        "http://localhost:11434/api/embed", json={"model": "bge-m3", "input": query}
    ).json()["embeddings"][0]
    result = collection.query(query_embeddings=[vec], n_results=3, where={"lang": lang})
    contexts[query] = "\n---\n".join(result["documents"][0])
    print(query, "->", [(i, round(d, 4)) for i, d in zip(result["ids"][0], result["distances"][0])], flush=True)

rows = []
for name, line, position, kinds in VARIANTS:
    print(f"\n########## {name}", flush=True)
    for kind, lang, query in QUESTIONS:
        if kind not in kinds:
            continue
        prompt = build_prompt(line, position, contexts[query], query)
        print(f"\n--- [{kind}] {lang.upper()}: {query}", flush=True)
        for run in range(1, RUNS + 1):
            data = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": "llama3.2:1b", "prompt": prompt, "stream": False},
            ).json()
            answer = data["response"]
            print(f"run {run} [{data.get('eval_count')} tok]: {answer!r}", flush=True)
            rows.append(
                {
                    "variant": name,
                    "kind": kind,
                    "lang": lang,
                    "query": query,
                    "run": run,
                    "answer": answer,
                    "mentions_30": bool(re.search(r"\b30\b|thirty|trinta", answer, re.I)),
                    "mentions_lisbon": bool(re.search(r"lisbon|lisboa", answer, re.I)),
                    "says_404": "404" in answer,
                }
            )
        with open(f"{OUT}/rewordings_results.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

print("\n===== AUTO COUNTS (raw flags only, answers still need reading by hand) =====", flush=True)
for name, _, _, kinds in VARIANTS:
    print(f"\n{name}")
    for kind in kinds:
        for lang in ("en", "pt"):
            cell = [r for r in rows if r["variant"] == name and r["kind"] == kind and r["lang"] == lang]
            print(
                f"  {kind:8}{lang}: mentions 30 {sum(r['mentions_30'] for r in cell)}/{len(cell)}"
                f" | Lisbon {sum(r['mentions_lisbon'] for r in cell)}/{len(cell)}"
                f" | says 404 {sum(r['says_404'] for r in cell)}/{len(cell)}"
            )
print("\nDONE", flush=True)
