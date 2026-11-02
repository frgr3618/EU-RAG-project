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
| Prompt + answer with retrieved chunks | `rag.py` | Working, prompt still being tuned |

## How it works so far

**baseline.py** sends one question to Llama 3.2 1B through the Ollama API and prints the answer. This is the reference point for the RAG version.

**scrape.py** downloads the page for each language, keeps only the main article, extracts the text of headings, paragraphs and list items, and saves one file per language to `data/{lang}_data.txt`. Each file has 120 lines, and line N has the same content in every language.

**chunk.py** groups neighbouring lines into chunks of at most 600 characters, cutting only between lines and repeating the last line of a chunk at the start of the next one (overlap). Each language is chunked separately, which gives 151 chunks in total. Each chunk is stored as a dict with its text, language, chunk id (for example `pt_5`) and source URL, and the full list is saved to `data/chunks.json`.

**embed.py** is a small test of the embedding model. It embeds a Portuguese question, an English sentence about delivery and a Portuguese sentence about returns, and compares them with the dot product (equal to cosine similarity, since the vectors are normalized). The English delivery sentence scored higher (0.63) than the Portuguese returns sentence (0.48), which shows the multilingual model matches on meaning rather than language.

**search.py** loads the chunks, embeds all of them with BGE-M3 through Ollama in one request, embeds the question, scores every chunk by dot product and prints the top 3. For "qual é o tempo medio de entrega?" the top results contain the rule that the seller must deliver within 30 days.

**index.py** stores the chunks in a Chroma vector database (`chroma_db/`, not tracked in git), so they are embedded once instead of on every search. Each chunk is saved with its id, text, BGE-M3 vector and metadata (language and source URL). The collection uses cosine distance instead of Chroma's default squared Euclidean distance, and is written with `upsert`, so running the script again updates existing chunks instead of duplicating them.

**query.py** opens the stored collection, embeds only the question ("I never received my order") and asks Chroma for the 3 closest chunks in the chosen language, printing each chunk id and its distance. The language is set by hand for now and is applied as a metadata filter, so the top results are not filled with translations of the same text.

**rag.py** is the full pipeline. It retrieves the 3 closest chunks in the question's language the same way as `query.py`, pastes them into a prompt together with the question, sends the prompt to Llama 3.2 1B and prints the answer, followed by the id and distance of each chunk used.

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
- The model handles the "say you don't know" instruction badly. With the line "If the answer is not in the context, say that you don't know." in the prompt, it refused a question whose answer was in the retrieved chunks: 0 of 10 answers mentioned the 30-day delivery rule (5 runs each in English and Portuguese). Without the line, all 10 mentioned it and 7 were fully correct when read by hand. However, on three questions the page cannot answer (5 runs each in English and Portuguese), it refused in only 6 of 30 runs and sometimes invented facts, such as a fine for late delivery. The line is currently removed from `rag.py` while better wording is tested, so its answers can be unreliable.

## Next steps

- Test new wordings of the "say you don't know" instruction on questions the page can and cannot answer.
- Compare the RAG answers with `baseline.py`.
- Detect the question's language automatically instead of setting it by hand.
- Later: build a small test set of questions and compare chunking methods.
