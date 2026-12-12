# RAG Document Q&A System

Ask questions about a PDF and get answers grounded in the document, with page citations.

**Stack:** Python, pypdf, Sentence-Transformers (all-MiniLM-L6-v2), ChromaDB, Gemini API, Google Colab

## How it works
PDF -> text per page -> chunks (800 chars, 150 overlap) -> embeddings -> ChromaDB
Question -> embedding -> top-8 similar chunks -> LLM answers using only those chunks, with page citations

## Run it
1. Open `rag_document_qa.ipynb` in Google Colab (File -> Upload notebook).
2. Upload a PDF named `sample.pdf` (built with the RAG paper: arxiv.org/abs/2005.11401).
3. Add a Colab secret named `GEMINI_API_KEY` (key from aistudio.google.com) and enable notebook access.
4. Runtime -> Run all.

## Evaluation (RAG paper, keyword hit rate)
| Experiment | Result |
|---|---|
| Chunk size 300 / 500 / 800 / 1500 (tuning set, k=4) | 100% / 90% / 90% / 70% |
| Top-k 1 / 2 / 4 / 6 / 8 (size 800) | 70% / 70% / 90% / 90% / 100% |
| Held-out set, size 800 (k=4 / k=8) | 80% / 90% |

## Limitations
20 test questions in total, keyword matching as a proxy for correctness, one document.

## Next steps
Hybrid search, reranking, sentence-aware chunking, latency measurement, OpenAI comparison.
