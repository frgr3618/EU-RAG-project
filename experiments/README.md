# Experiments

Test scripts and raw results behind [docs/error_analysis.md](../docs/error_analysis.md).
The scripts were written by Claude (AI assistant). Every answer in the results was read and counted by hand.

- `2026-11-02/`: the "say you don't know" instruction, kept, deleted and reworded.
- `2026-12-03/`: few-shot examples, and a test that the retrieved chunks really reach the model.

Each script sits next to its printed output (`*_output.txt`) and raw answers (`*_results.json`).
Answers vary between runs (temperature 0.8), so a rerun gives slightly different counts.
