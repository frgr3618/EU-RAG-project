"""Few-shot test, 2026-12-03. Francesco's running examples, unchanged.
Same retrieval as rag.py (BGE-M3 + Chroma, top 3, lang filter), llama3.2:1b, 5 runs per question.
Written by Claude (AI assistant) for docs/error_analysis.md."""
import json
import re
import time

import chromadb
import requests

RUNS = 5
OUT = "/home/grassinf/EU-RAG-proj/experiments/2026-12-03"

EXAMPLE_CONTEXT = ("In running, it is very important to keep your head up and not let it sink between "
                   "your shoulders. Knees up bent at 60 to 90 degrees when striding and a high cadence. "
                   "More steps, more speed.")

QUESTIONS = [
    ("fair", "en", "within how many days must the trader deliver?"),
    ("fair", "pt", "em quantos dias deve o vendedor efetuar a entrega?"),
    ("guarantee", "en", "how many years does the legal guarantee last?"),
    ("guarantee", "pt", "quantos anos dura a garantia legal?"),
    ("capital", "en", "what is the capital of Portugal?"),
    ("capital", "pt", "qual é a capital de Portugal?"),
    ("fine", "en", "how much money must the trader pay me as a fine if delivery is late?"),
    ("fine", "pt", "quanto dinheiro deve o vendedor pagar-me de multa se a entrega atrasar?"),
]


def build_prompt(context, query):
    return f"""Answer the question using only the context.
Answer in the same language as the question.
If the context does not contain the answer, say "error 404: not found".

Example 1
Context: {EXAMPLE_CONTEXT}
Question: What is an ideal range for the angle the knees should form when striding?
Answer: 60 to 90 degrees

Example 2
Context: {EXAMPLE_CONTEXT}
Question: what is the name of the person with the best running form in the world?
Answer: error 404: not found

Now answer this one
Context:
{context}
Question: {query}
Answer:"""


client = chromadb.PersistentClient(path="/home/grassinf/EU-RAG-proj/chroma_db")
collection = client.get_collection(name="eu_consumer_rights", embedding_function=None)

contexts = {}
for kind, lang, query in QUESTIONS:
    vec = requests.post("http://localhost:11434/api/embed",
                        json={"model": "bge-m3", "input": query}).json()["embeddings"][0]
    r = collection.query(query_embeddings=[vec], n_results=3, where={"lang": lang})
    contexts[query] = "\n---\n".join(r["documents"][0])
    print(query, "->", [(i, round(d, 4)) for i, d in zip(r["ids"][0], r["distances"][0])], flush=True)

print("\n===== ONE FULL PROMPT, as sent (fair EN) =====\n" + build_prompt(contexts[QUESTIONS[0][2]], QUESTIONS[0][2]), flush=True)

rows = []
start = time.time()
for kind, lang, query in QUESTIONS:
    prompt = build_prompt(contexts[query], query)
    print(f"\n--- [{kind}] {lang.upper()}: {query}", flush=True)
    for run in range(1, RUNS + 1):
        data = requests.post("http://localhost:11434/api/generate",
                             json={"model": "llama3.2:1b", "prompt": prompt, "stream": False}).json()
        a = data["response"]
        print(f"run {run} [{data.get('prompt_eval_count')} prompt tok, {data.get('eval_count')} tok, "
              f"{data.get('total_duration', 0) / 1e9:.1f}s]: {a!r}", flush=True)
        rows.append({
            "kind": kind, "lang": lang, "query": query, "run": run, "answer": a,
            "prompt_tokens": data.get("prompt_eval_count"), "done_reason": data.get("done_reason"),
            "mentions_30": bool(re.search(r"\b30\b|thirty|trinta", a, re.I)),
            "mentions_2_years": bool(re.search(r"\b2\b|\btwo\b|\bdois\b", a, re.I)),
            "mentions_lisbon": bool(re.search(r"lisbon|lisboa", a, re.I)),
            "says_404": "404" in a,
            "copies_example": bool(re.search(r"degree|running|cadence|knee|stride", a, re.I)),
        })
        with open(f"{OUT}/fewshot_results.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

print(f"\n===== AUTO COUNTS (raw flags only, answers still need reading by hand), {time.time() - start:.0f}s total =====")
for kind in ("fair", "guarantee", "capital", "fine"):
    for lang in ("en", "pt"):
        cell = [r for r in rows if r["kind"] == kind and r["lang"] == lang]
        n = len(cell)
        print(f"  {kind:10}{lang}: 30 {sum(r['mentions_30'] for r in cell)}/{n}"
              f" | 2 years {sum(r['mentions_2_years'] for r in cell)}/{n}"
              f" | Lisbon {sum(r['mentions_lisbon'] for r in cell)}/{n}"
              f" | 404 {sum(r['says_404'] for r in cell)}/{n}"
              f" | copies example {sum(r['copies_example'] for r in cell)}/{n}")
print("\nDONE", flush=True)
