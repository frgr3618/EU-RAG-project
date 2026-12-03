# EU-RAG-project

A retrieval-augmented generation (RAG) project built step by step, without frameworks, to learn how each part works.

The source text is the EU "Your Europe" page on consumer rights for shopping, in four languages: Portuguese, English, Spanish and Italian. The goal is to answer consumer questions in any of these languages using a small local model, and to compare the answers with and without retrieval.

## Status

Work in progress.

| Step | File | Status |
|---|---|---|
| Baseline: ask the model directly, no retrieval | `baseline.py` | Done |
| Scrape the source page in 4 languages | `scrape.py` | Done |
| Split the text into chunks | `chunk.py` | Done |
| Embeddings (BGE-M3) | `embed.py` | Done |
| Manual search (dot product, top 3) | `search.py` | Done |
| Vector store (Chroma): index the chunks | `index.py` | Done |
| Query the vector store (top 3) | `query.py` | Done |
| Prompt + answer with retrieved chunks | `rag.py` | Working, refusals unsolved (see Error analysis) |

## How it works so far

**baseline.py** sends one question to Llama 3.2 1B through the Ollama API and prints the answer. This is the reference point for the RAG version.

**scrape.py** downloads the page for each language, keeps only the main article, extracts the text of headings, paragraphs and list items, and saves one file per language to `data/{lang}_data.txt`. Each file has 120 lines, and line N has the same content in every language.

**chunk.py** groups neighbouring lines into chunks of at most 600 characters, cutting only between lines and repeating the last line of a chunk at the start of the next one (overlap). Each language is chunked separately, which gives 151 chunks in total. Each chunk is stored as a dict with its text, language, chunk id (for example `pt_5`) and source URL, and the full list is saved to `data/chunks.json`.

**embed.py** is a small test of the embedding model. It embeds a Portuguese question, an English sentence about delivery and a Portuguese sentence about returns, and compares them with the dot product (equal to cosine similarity, since the vectors are normalized). The English delivery sentence scored higher (0.63) than the Portuguese returns sentence (0.48), which shows the multilingual model matches on meaning rather than language.

**search.py** loads the chunks, embeds all of them with BGE-M3 through Ollama in one request, embeds the question, scores every chunk by dot product and prints the top 3. For "qual é o tempo medio de entrega?" the top results contain the rule that the seller must deliver within 30 days.

**index.py** stores the chunks in a Chroma vector database (`chroma_db/`, not tracked in git), so they are embedded once instead of on every search. Each chunk is saved with its id, text, BGE-M3 vector and metadata (language and source URL). The collection uses cosine distance instead of Chroma's default squared Euclidean distance, and is written with `upsert`, so running the script again updates existing chunks instead of duplicating them.

**query.py** opens the stored collection, embeds only the question ("I never received my order") and asks Chroma for the 3 closest chunks in the chosen language, printing each chunk id and its distance. The language is set by hand for now and is applied as a metadata filter, so the top results are not filled with translations of the same text.

**rag.py** is the full pipeline. It retrieves the 3 closest chunks in the question's language the same way as `query.py`, pastes them into a prompt together with the question, sends the prompt to Llama 3.2 1B and prints the answer, followed by the id and distance of each chunk used.

## Error analysis: can a 1B model say "I don't know"?

A RAG system should answer when the retrieved chunks contain the answer, and refuse when they don't. Tests on 2 questions the page answers and 2 or 3 it doesn't, in English and Portuguese, 5 runs each (2 November and 3 December 2026), show that Llama 3.2 1B cannot do both. Full write-up with every question, prompt and answer: [docs/error_analysis.md](docs/error_analysis.md). Scripts (written by Claude, an AI assistant) and raw outputs: [experiments/](experiments/).

- **Retrieval works.** For the answerable questions, all 3 retrieved chunks contain the answer. When the chunks were edited to say 45 days instead of 30, the model answered 45 in 10 of 10 runs, so the retrieved text really reaches the model. Without the chunks, it does not know the rule at all.
- **The model cannot judge whether the answer is in the text.** Its behaviour follows the prompt wording: with a refusal instruction it refuses almost everything, and without one it answers almost everything, including questions the page does not cover.

| Prompt version | Delivery question: answer mentions 30 days (of 10) | Questions the page can't answer: refused (of 20) |
|---|---|---|
| No refusal instruction (`rag.py` now) | 10 | 6 |
| "If the answer is not in the context, say that you don't know." | 0 | 20 |
| "Look for the answer first and refuse only if nothing relevant is there." | 10 | 5 |
| 'If you do not find anything say "error 404: not found".' | 5 | 20 |
| Both lines above together, before / after the context | 5 / 5 | 16 / 18 |
| Two few-shot examples + the "error 404" rule | 1 | 19 |
| Two few-shot examples, no rule | 8 | 4 |

The 5s are all the Portuguese question copying a nearby sentence; the English question was refused in 5 of 5 runs.

- **A distance threshold would not fix it either.** In English, a question the page cannot answer (a fine for late delivery) was closer to its chunks than one it can answer (the legal guarantee).
- Research calls this ability *negative rejection*, and even large models struggle with it ([RGB benchmark, Chen et al., AAAI 2024](https://arxiv.org/abs/2309.01431)). Possible fixes are listed at the end of the write-up.

## Setup

Requirements:

- Python 3.13
- [Ollama](https://ollama.com) running locally, with both models pulled:

  ```
  ollama pull llama3.2:1b
  ollama pull bge-m3
  ```

Create a virtual environment and install the packages:

```
python3 -m venv .venv
source .venv/bin/activate
pip install requests beautifulsoup4 numpy chromadb
```

## Usage

The `data/` folder is not tracked in git. Create it by running the scraper first:

```
mkdir -p data
python scrape.py
python chunk.py
python search.py
python index.py
python query.py
python baseline.py
python rag.py
```

Everything runs on CPU. The first call after starting Ollama can take around 30 seconds while a model loads, and embedding all chunks in `search.py` or `index.py` takes one to three minutes.

## Known issues

- Some scraped text is page layout, not content. The heading "Still need help?" appears 13 times on the page and ends up in 69 of the 151 chunks (25 start with it), in all four languages. The page's help form (its questions and answer buttons, such as "What went wrong?" and "My order hasn't arrived") is scraped too, in en_5, en_6, pt_7, es_7 and it_7. This adds noise to search results and to the context given to the model. To address during the chunking experiments.
- The model cannot reliably tell when the retrieved chunks do not contain the answer (see Error analysis above). `rag.py` currently has no refusal instruction, so it may invent answers to questions the page does not cover, such as a fine for late delivery.

## Next steps

- Fix the refusal problem found in the error analysis (options: a stronger model, or checks outside the prompt).
- Compare the RAG answers with `baseline.py`.
- Detect the question's language automatically instead of setting it by hand.
- Later: build a small test set of questions and compare chunking methods.
