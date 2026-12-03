"""2026-12-03, two tests. Written by Claude (AI assistant) for docs/error_analysis.md.

TEST 1, option A: his two running examples, but the rule line
'If the context does not contain the answer, say "error 404: not found".' is DELETED.
Same 8 questions as fewshot.py, 5 runs each.

TEST 2, is retrieval connected to the model? Delivery question, EN + PT, 3 conditions, 5 runs each:
  baseline     = question only, no chunks (what baseline.py does)
  real chunks  = rag.py's current prompt with the real retrieved chunks (they say 30 days)
  edited 45    = same prompt, but every "30" in the retrieved chunks replaced by "45".
                 The model cannot know 45 from memory, so answering 45 proves it reads the chunks.
"""
import json
import re
import time

import chromadb
import requests

RUNS = 5
OUT = "/home/grassinf/EU-RAG-proj/experiments/2026-12-03"
GEN = "http://localhost:11434/api/generate"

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


def option_a_prompt(context, query):
    # fewshot.py prompt with the third line (the rule) removed, nothing else changed
    return f"""Answer the question using only the context.
Answer in the same language as the question.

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


def rag_py_prompt(context, query):
    # copied from rag.py lines 28-35 as they are today
    return f"""Answer the question using only the context below.
Answer in the same language as the question.

Context:
{context}

Question: {query}
Answer:"""


def flags(a):
    return {
        "mentions_30": bool(re.search(r"\b30\b|thirty|trinta", a, re.I)),
        "mentions_45": bool(re.search(r"\b45\b|forty-five|quarenta e cinco", a, re.I)),
        "mentions_2_years": bool(re.search(r"\b2\b|\btwo\b|\bdois\b", a, re.I)),
        "mentions_lisbon": bool(re.search(r"lisbon|lisboa", a, re.I)),
        "says_404": "404" in a,
        "copies_example": bool(re.search(r"degree|running|cadence|knee|stride", a, re.I)),
    }


def ask(prompt):
    d = requests.post(GEN, json={"model": "llama3.2:1b", "prompt": prompt, "stream": False}).json()
    return d["response"], d.get("prompt_eval_count"), d.get("eval_count")


client = chromadb.PersistentClient(path="/home/grassinf/EU-RAG-proj/chroma_db")
collection = client.get_collection(name="eu_consumer_rights", embedding_function=None)

contexts = {}
for kind, lang, query in QUESTIONS:
    vec = requests.post("http://localhost:11434/api/embed",
                        json={"model": "bge-m3", "input": query}).json()["embeddings"][0]
    r = collection.query(query_embeddings=[vec], n_results=3, where={"lang": lang})
    contexts[query] = "\n---\n".join(r["documents"][0])
    print(query, "->", [(i, round(d, 4)) for i, d in zip(r["ids"][0], r["distances"][0])], flush=True)

rows = []
start = time.time()


def save():
    with open(f"{OUT}/option_a_and_connection_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


print("\n\n#################### TEST 1: OPTION A (examples kept, rule line deleted)", flush=True)
print("\n===== ONE FULL PROMPT, as sent (fair EN) =====\n" + option_a_prompt(contexts[QUESTIONS[0][2]], QUESTIONS[0][2]), flush=True)
for kind, lang, query in QUESTIONS:
    prompt = option_a_prompt(contexts[query], query)
    print(f"\n--- [{kind}] {lang.upper()}: {query}", flush=True)
    for run in range(1, RUNS + 1):
        a, ptok, tok = ask(prompt)
        print(f"run {run} [{ptok} prompt tok, {tok} tok]: {a!r}", flush=True)
        rows.append({"test": "option_a", "kind": kind, "lang": lang, "query": query, "run": run,
                     "answer": a, "prompt_tokens": ptok, **flags(a)})
        save()

print("\n\n#################### TEST 2: IS RETRIEVAL CONNECTED TO THE MODEL?", flush=True)
for kind, lang, query in QUESTIONS[:2]:
    real = contexts[query]
    edited = re.sub(r"\b30\b", "45", real)
    print(f"\n'30' occurrences in the real chunks: {len(re.findall(r'\b30\b', real))}, "
          f"in the edited chunks: {len(re.findall(r'\b30\b', edited))}; "
          f"'45' in real: {len(re.findall(r'\b45\b', real))}, in edited: {len(re.findall(r'\b45\b', edited))}", flush=True)
    if lang == "en":
        print("\n===== EDITED CONTEXT as sent (EN) =====\n" + edited, flush=True)
    conditions = [
        ("baseline (no chunks)", query),
        ("real chunks (30)", rag_py_prompt(real, query)),
        ("edited chunks (45)", rag_py_prompt(edited, query)),
    ]
    for cond, prompt in conditions:
        print(f"\n--- {lang.upper()} | {cond}: {query}", flush=True)
        for run in range(1, RUNS + 1):
            a, ptok, tok = ask(prompt)
            print(f"run {run} [{ptok} prompt tok, {tok} tok]: {a!r}", flush=True)
            rows.append({"test": "connection", "condition": cond, "lang": lang, "query": query,
                         "run": run, "answer": a, "prompt_tokens": ptok, **flags(a)})
            save()

print(f"\n===== AUTO COUNTS (raw flags only, answers still need reading by hand), {time.time() - start:.0f}s total =====")
print("\nOPTION A")
for kind in ("fair", "guarantee", "capital", "fine"):
    for lang in ("en", "pt"):
        c = [r for r in rows if r["test"] == "option_a" and r["kind"] == kind and r["lang"] == lang]
        n = len(c)
        print(f"  {kind:10}{lang}: 30 {sum(r['mentions_30'] for r in c)}/{n} | 2 years {sum(r['mentions_2_years'] for r in c)}/{n}"
              f" | Lisbon {sum(r['mentions_lisbon'] for r in c)}/{n} | 404 {sum(r['says_404'] for r in c)}/{n}"
              f" | copies example {sum(r['copies_example'] for r in c)}/{n}")
print("\nCONNECTION")
for cond in ("baseline (no chunks)", "real chunks (30)", "edited chunks (45)"):
    for lang in ("en", "pt"):
        c = [r for r in rows if r["test"] == "connection" and r["condition"] == cond and r["lang"] == lang]
        n = len(c)
        print(f"  {cond:22}{lang}: 30 {sum(r['mentions_30'] for r in c)}/{n} | 45 {sum(r['mentions_45'] for r in c)}/{n}"
              f" | prompt tokens {c[0]['prompt_tokens']}")
print("\nDONE", flush=True)
