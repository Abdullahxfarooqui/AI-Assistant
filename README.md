# AI-Assistant

Question answering and analytics over large tabular documents. The design rule is that Python computes and the LLM interprets: every statistic, trend and anomaly is calculated in pandas, and the model is used only to route the query and to write the interpretation of numbers it did not produce.

This is the first-generation, single-package implementation. Its modular successor is [Rag-Data-Analyst](https://github.com/Abdullahxfarooqui/Rag-Data-Analyst).

## Architecture

```
upload -> extraction -> chunking -> embedding -> FAISS index
                                                     |
query -> intent router -> mode handler -> retrieval -+-> answer + statistics + charts
```

| Stage | Module | Responsibility |
|---|---|---|
| Extraction | `core/extractor.py`, `core/data_engine.py`, `core/pdf_processor.py` | Page-wise, streaming table extraction from PDF, Excel and CSV files in the 15 to 50 MB range. Every row is preserved; nothing is deduplicated. |
| Statistics | `core/data_engine.py` | Totals, averages, extrema, trend detection and anomaly detection, computed in pandas. |
| Chunking | `core/chunker.py` | Structured chunks rendered as Markdown tables, with statistics carried in chunk metadata and sizes tuned to the model's context window. |
| Embedding | `core/embedder.py` | `text-embedding-3-small` (1,536 dimensions) through OpenRouter, batched, with retry and backoff. |
| Retrieval | `core/vector_store.py` | FAISS index with merging of neighbouring context. |
| Routing | `core/query_router.py` | Classifies every query into exactly one of four modes. |
| Generation | `core/rag_engine.py` | Mode handlers, prompt assembly, and validation of the response against the retrieved context. |
| Interface | `app.py` | Streamlit UI with Plotly time-series, bar, pie, histogram and heatmap views. |

## Intent routing

Each query is assigned to exactly one mode, and the mode decides which code path runs.

| Mode | Trigger | Result |
|---|---|---|
| `DATA_QUERY` | Columns, metrics, statistics or charts | Computed statistics, visualisations and a written interpretation |
| `DOCUMENT_OVERVIEW` | "What is in this file?" | Rows, columns, categories, missing values and date ranges |
| `FREEFORM_QUERY` | General chat unrelated to the dataset | Declined; the engine answers data questions only |
| `SYSTEM_TASK` | Bug reports or requests to change the engine | A guidance message |

Visualisations are produced for `DATA_QUERY` and never for the other modes.

## Guarding against invented numbers

- Statistics come from pandas, so the model is never asked for a figure it could calculate.
- `validate_response_against_context` checks a generated answer for numerical or statistical claims that are absent from the retrieved context, and for hedged or speculative phrasing around figures.

## Running it

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY="<your key>"   # or set it in .streamlit/secrets.toml
streamlit run app.py
```

The key is read from Streamlit secrets first and the environment second. No key is stored in the repository, and the embeddings client raises `EmbeddingConfigError` if none is configured.

## Tests

```bash
python -m pytest tests
```

15 tests: 9 pass and 6 fail. The failures are in tests written for the earlier two-way classifier and have not been updated for the four-mode router.

## Further reading

- [`IMPLEMENTATION_NOTES.md`](IMPLEMENTATION_NOTES.md)
- [`QUERY_ROUTING_GUIDE.md`](QUERY_ROUTING_GUIDE.md)
- [`QUERY_CLASSIFICATION_README.md`](QUERY_CLASSIFICATION_README.md)
