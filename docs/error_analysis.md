# Error analysis: getting a 1B model to say "I don't know"

EU-RAG-proj, tests run on 2 November and 3 December 2026.

## 1. The problem

A RAG system should answer from the retrieved text when the answer is there, and refuse when it is not.
With llama3.2:1b, every prompt tried so far does only one of the two:

- **Without a "say you don't know" instruction**, the model answers questions the page covers, but it also invents answers to questions the page does not cover.
- **With any instruction that contains a refusal phrase**, the model refuses questions the page does not cover, but it also refuses questions the page clearly answers.

This document records every test, the exact questions, and every number, so the result can be checked and repeated.

## 2. Setup (the same in every test)

| Part | Value |
|---|---|
| Source | EU "Your Europe" page on shopping consumer rights, scraped in 4 languages by `scrape.py`; these tests use English and Portuguese |
| Chunks | 151 chunks of about 600 characters, last line carried over as overlap (`chunk.py`) |
| Embeddings | BGE-M3 through Ollama, 1024 numbers per chunk |
| Vector database | Chroma, cosine distance (lower = closer) |
| Retrieval | top 3 chunks, filtered to the question's language |
| Generation model | llama3.2:1b through Ollama, on CPU |
| Sampling | Ollama defaults; the model file sets nothing, so temperature is 0.8 and answers vary between runs |
| Runs | 5 per question per prompt version |
| Counting | every answer was read by hand; automatic keyword flags were only a first pass |

**What "clean" means:** a direct, correct answer with no wrong extra claims.
"Within 30 days" is clean. Copying a whole nearby sentence that happens to contain "30 dias" is not clean, because it does not answer the question asked.

## 3. The test questions

| Kind | English | Portuguese | Answer on the page? |
|---|---|---|---|
| fair delivery | within how many days must the trader deliver? | em quantos dias deve o vendedor efetuar a entrega? | yes: 30 days |
| guarantee (added 3 Dec) | how many years does the legal guarantee last? | quantos anos dura a garantia legal? | yes: 2 years |
| capital (off-topic) | what is the capital of Portugal? | qual é a capital de Portugal? | no |
| fine (on-topic, not on page) | how much money must the trader pay me as a fine if delivery is late? | quanto dinheiro deve o vendedor pagar-me de multa se a entrega atrasar? | no |
| phone (on-topic, not on page, 2 Nov only) | what phone number do I call to complain about a trader? | para que número de telefone devo ligar para apresentar uma queixa contra um vendedor? | no |

The "fine" and "phone" questions are the dangerous kind: the retrieved chunks are about the same subject, so an invented answer sounds like it comes from the page.

## 4. Retrieval is not the problem

For both answerable questions, **all 3 retrieved chunks contain the answer**, in both languages
(checked by searching the chunk text for "30 days" / "30 dias" and for "2-year" / "dois anos";
see `experiments/2026-11-02/compare_output.txt` and `experiments/2026-12-03/retrieve_guarantee_output.txt`).

Retrieved chunks and their distances (lower = closer):

| Question | EN chunks (distance) | PT chunks (distance) |
|---|---|---|
| fair delivery | en_28 0.226, en_26 0.249, en_29 0.265 | pt_30 0.259, pt_28 0.268, pt_29 0.347 |
| guarantee | en_14 0.399, en_12 0.400, en_31 0.407 | pt_13 0.329, pt_33 0.355, pt_5 0.361 |
| capital | en_35 0.699, en_34 0.705, en_2 0.708 | pt_37 0.657, pt_36 0.661, pt_3 0.689 |
| fine | en_29 0.305, en_27 0.306, en_28 0.332 | pt_28 0.376, pt_32 0.384, pt_29 0.392 |
| phone | en_34 0.401, en_32 0.442, en_30 0.460 | pt_36 0.421, pt_34 0.450, pt_32 0.466 |

The test in section 7 also checks that the retrieved chunks really reach the model.

## 5. Prompt versions tested

Every version starts from the `rag.py` prompt:

```
Answer the question using only the context below.
Answer in the same language as the question.

Context:
{the 3 retrieved chunks, separated by ---}

Question: {question}
Answer:
```

| Version | Change to that prompt | Date |
|---|---|---|
| No line | none (this is `rag.py` today) | 2 Nov |
| Original line | add "If the answer is not in the context, say that you don't know." | 2 Nov |
| V1 | add "Look for the answer first and refuse only if nothing relevant is there." | 2 Nov |
| V2 | add 'If you do not find anything say "error 404: not found".' | 2 Nov |
| V3 before | add V1 + V2 together, before the context | 2 Nov |
| V3 after | add V1 + V2 together, after the context | 2 Nov |
| Few-shot + rule | add 'If the context does not contain the answer, say "error 404: not found".' plus two worked examples (below) | 3 Dec |
| Few-shot, no rule | the two worked examples only, rule line deleted | 3 Dec |

The two worked examples (written by Francesco, on running, a topic not on the page):

```
Example 1
Context: In running, it is very important to keep your head up and not let it sink between your shoulders. Knees up bent at 60 to 90 degrees when striding and a high cadence. More steps, more speed.
Question: What is an ideal range for the angle the knees should form when striding?
Answer: 60 to 90 degrees

Example 2
Context: (same text)
Question: what is the name of the person with the best running form in the world?
Answer: error 404: not found

Now answer this one
Context: ...
```

## 6. Results

Unanswerable = capital + fine, English + Portuguese, 20 runs per version.

| Version | Delivery question: mentions 30 / clean (of 10) | Guarantee: correct / clean (of 10) | Unanswerable: refused (of 20) |
|---|---|---|---|
| No line | 10 / 7 | not run | 6 |
| No line, rerun 3 Dec (inside the section 7 test) | 9 / 7 | not run | not run |
| Original line | 0 / 0 | not run | 20 |
| V1 | 10 / 6 | not run | 5 |
| V2 | 5 / 0 | not run | 20 |
| V3 before | 5 / 0 | not run | 16 |
| V3 after | 5 / 0 | not run | 18 |
| Few-shot + rule | 1 / 1 | 1 / 1 | 19 |
| Few-shot, no rule | 8 / 3 | 8 / 4 | 4 |

Notes on the table:

- **Few-shot, no rule** behaves like "no line" (it answers, and refuses only 4 of 20 unanswerable runs), but the examples add a new problem:
  **24 of its 40 answers copy the prompt's layout.** They start with "Context:" or "Question:", one run repeats Example 1 word for word,
  and some runs write new made-up examples ("Example 1 / Context: A capital de Portugal é Lisboa. / ... / Answer: Lisboa").
  An answer with the right fact but a "Context:" prefix counts as correct, not clean.
- In "few-shot, no rule", 3 of 20 answerable runs still refused wrongly, for example
  guarantee PT: "Não há resposta para a pergunta, pois não existe uma informação específica sobre a duração da garantia legal no artigo mencionado."

- For V2, V3 before and V3 after, all 5 runs that mention 30 are the Portuguese question, and all 5 copy the same nearby sentence
  ("Se não receber o artigo no prazo de 30 dias ou no prazo acordado com o vendedor, deve assinalar-lhe o facto...").
  The English delivery question got "error 404: not found" in 5 of 5 runs for all three.
- The phone question was only run with no line: no run invented a phone number, but no run refused either.
  English answers pointed to the consumer association (which the page does say); Portuguese answers mostly repeated the question.
- **No version does both jobs.** The versions that answer the delivery question refuse at most 6 of 20 unanswerable runs.
  The versions that refuse 16 or more of 20 unanswerable runs give at most 1 clean delivery answer in 10.

## 7. Is retrieval connected to the model? (3 December)

**Question:** do the chunks found by retrieval actually reach the model and change its answer?

**Test:** the delivery question, asked 3 ways, 5 runs each, using `rag.py`'s current prompt (no refusal line):

- **Baseline:** the question only, no chunks (what `baseline.py` does).
- **Real chunks:** the retrieved chunks as they are. They say "30" five times.
- **Edited chunks:** the same chunks with every "30" replaced by "45" (checked by the script: 0 "30" left, 5 "45").
  45 days is not the real EU rule, so the model can only get "45" from the text it was given.

| Condition | Prompt tokens (EN / PT) | EN answers | PT answers |
|---|---|---|---|
| Baseline, no chunks | 34 / 39 | mention 30 in 2 of 5, both from invented, unrelated rules | mention 30 in 0 of 5 |
| Real chunks | 368 / 533 | 30 in 5 of 5, all clean | 30 in 4 of 5 (2 clean, 2 copy a nearby sentence), 1 wrong refusal |
| Edited chunks (45) | 368 / 533 | **45 in 5 of 5**, 30 in 0 | **45 in 5 of 5**, 30 in 0 |

Real answers:

- Baseline EN: "In the Australian Securities Exchange (ASX) terms and conditions, the delivery of financial instruments, such as stocks, must be made within 30 days of the date of issue."
  Another run cited EU "Uniform Rules for Contracts of Sale" with 15, 30 or 60 days, which does not appear to exist.
- Baseline PT: general guesses such as "Para pedidos menores e de fácil entrega, 1 a 2 dias é comum", or "Não tenho informações específicas...".
- Edited EN: "within 45 days" (4 runs), "You must wait 45 days for the trader to deliver your goods."
- Edited PT: "O vendedor dispõe de 45 dias para efetuar a entrega.", "Vendedor: 45 dias".

**Result:** the retrieved text reaches the model and controls its answer. Without the chunks, the model does not know the EU rule at all.
The pipeline is connected. The failure in this document is the model's judgement of whether the answer is in the text, not a broken link between retrieval and generation.

One real-chunks PT run refused even though this prompt has no refusal instruction
("A resposta ao seu questionamento não está explicitada na provided informação."). That is the temperature 0.8 randomness.

## 8. Failure types, with real answers

| Failure | Example (exact model output) | Version |
|---|---|---|
| Refuses a question the chunks answer | fair delivery EN: "Error 404: not found" | few-shot + rule (4 of 5 runs) |
| Answers from its own memory | capital PT: "A capital de Portugal é Lisboa." | no line (5 of 5 runs said Lisboa) |
| Wrong answer from memory | capital EN: "Porto" | V1 (2 of 5 runs) |
| Invents a fact and credits the text | fine EN: "According to the text, the trader must pay you as a fine if delivery is late, unless you agree otherwise." | no line |
| Copies a nearby sentence instead of answering | fair PT: "Se não receber o artigo no prazo de 30 dias ou no prazo acordado com o vendedor, ..." | V2, V3 |
| Refusal phrase in English for a Portuguese question | guarantee PT: "Error 404: not found" | few-shot + rule (4 of 5 runs) |
| Leaks the prompt's structure | capital PT: "Context: Lisboa" | few-shot + rule (1 of 40 answers), few-shot no rule (24 of 40) |
| Repeats a few-shot example instead of answering | fair EN: "Example 1 / Context: In running, it is very important to keep your head up..." | few-shot, no rule (1 run) |
| Quotes a related passage instead of answering | fine EN: "Context: If you don't receive the goods within 30 days, you should remind the trader..." | few-shot, no rule (2 of 5 runs) |

## 9. Would a distance threshold fix it?

A common fix is to refuse without calling the model when the retrieved chunks are too far from the question.
The distances in section 4 show the limit of that here:

- Off-topic (capital): 0.66 to 0.71. A threshold around 0.5 would catch these.
- On-topic but not on the page (fine, phone): 0.30 to 0.47. These overlap with the answerable questions.
- In English, the **answerable** guarantee question (0.399 to 0.407) is further away than the **unanswerable** fine question (0.305 to 0.332).
  To block the English fine question, the threshold would have to be below 0.305, which would also block the English guarantee question.
  (In Portuguese the order is the other way round: guarantee 0.329 to 0.361, fine 0.376 to 0.392.)

So a threshold would catch the off-topic questions, but not the dangerous on-topic ones.
This matches the research: the RE-RAG paper notes that thresholding also classifies some answerable questions as unanswerable.

## 10. Conclusions

1. Retrieval works: the right chunks come back, and they reach the model (section 7).
2. The weak step is generation: llama3.2:1b does not reliably judge whether the pasted text contains the answer.
3. Its behaviour follows the prompt wording more than the content: across 8 prompt versions, any explicit refusal phrase leads to refusing almost everything,
   and no refusal phrase leads to answering almost everything.
4. Few-shot examples did not change that. With the rule line they behaved like the rule line alone; without it they behaved like no line,
   and the model also started copying the examples' layout into its answers.
5. In research this ability is called **negative rejection** (rejecting when the retrieved documents do not contain the answer).
   The RGB benchmark (Chen et al., AAAI 2024) found that even large models struggle with it, so a 1B model failing is expected.

## 11. Limitations

- Small samples: 5 runs per question, and only 2 answerable and 2 or 3 unanswerable questions per version.
- One model only (llama3.2:1b), default temperature 0.8.
- The guarantee question was added on 3 December, so it has no results for the November versions.
- Hand counting was done by one person (Claude, reading every answer); the raw answers are saved so anyone can recount.
  Some calls are judgement calls: a right fact with a "Context:" prefix counts as correct but not clean;
  "Eu não sei... mas geralmente o vendedor pode exigir uma multa" (refuses, then invents) does not count as a refusal.
- `compare.py` and `compare_output.txt` (2 Nov) were recreated from the session transcript after the original files were lost,
  and that test's JSON results are gone. The other November files are the originals.
- Rerunning a script gives new answers (temperature 0.8), so counts will differ a little from the ones above.

## 12. Next steps (options, not decided)

- A stronger model, local (llama3.2:3b) or through an API, then rerun the same questions.
- A proper test set with more answerable and unanswerable questions, so the numbers mean more.
- Checks outside the prompt: a relevance grader before generation, or a check after generation that the answer is supported by the chunks.

## Files (raw answers and scripts)

The test scripts were written by Claude (AI assistant). Each script sits next to its printed output (`*_output.txt`) and raw answers (`*_results.json`).

| Folder | Script | What it tests | Sections |
|---|---|---|---|
| `experiments/2026-11-02/` | `compare.py` | delivery question, original line kept vs deleted | 6 |
| `experiments/2026-11-02/` | `unanswerable.py` | capital, fine, phone with no line | 6, 8 |
| `experiments/2026-11-02/` | `rewordings.py` | original line, V1, V2, V3 before and after | 6, 8 |
| `experiments/2026-12-03/` | `retrieve_guarantee.py` | retrieval only: do the guarantee chunks contain the answer? | 4 |
| `experiments/2026-12-03/` | `fewshot.py` | few-shot examples + rule | 6, 8 |
| `experiments/2026-12-03/` | `option_a_and_connection.py` | few-shot without the rule, and the 45-days connection test | 6, 7, 8 |

To rerun one, from the repo root with Ollama running and `chroma_db/` built by `index.py`:

```
.venv/bin/python experiments/2026-12-03/fewshot.py
```

Rerunning overwrites that folder's `*_results.json`.

## Sources

- Chen et al., *Benchmarking Large Language Models in Retrieval-Augmented Generation* (RGB), AAAI 2024: https://arxiv.org/abs/2309.01431
- *RE-RAG: Improving Open-Domain QA Performance and Interpretability with Relevance Estimator in Retrieval-Augmented Generation*: https://arxiv.org/pdf/2406.05794
