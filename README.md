# Banking Knowledge Assistant — Advanced RAG (Module 06)

**Student:** Muhammad Sarmad Usman  
**Registration:** TRN-2026-000296  
**Domain:** Retail banking operations and customer support  
**Dataset:** 25 synthetic documents, 5 categories, 5 file formats (PDF, DOCX, TXT, CSV, Markdown)

## 1. Problem and intended users
This project is a small internal knowledge assistant for bank customer-support staff and customers who need quick answers about account opening, cards and payments, loans, digital security, and complaints. It retrieves policy passages and returns a short answer with chunk-level citations. It is not connected to customer accounts, payment rails, credit decisions, or live bank systems.

## 2. Dataset and metadata
All documents are fictional training examples. Each source has a filename, category, version, effective date, source label, owner and allowed-role metadata. The catalogue is in `data/documents/metadata.json`. The 25 source files are split across five categories and five formats. No Orbit Labs classroom dataset or confidential bank data is used.

## 3. Architecture
Offline ingestion: LangChain loaders → cleaning → `RecursiveCharacterTextSplitter` → Hugging Face sentence embeddings → persistent Chroma vector store. At query time, the application runs dense search, BM25 keyword search, or hybrid Reciprocal Rank Fusion (RRF). The hybrid score is the sum of `1 / (60 + rank)` over the dense and BM25 lists. The API assembles labelled context, generates a response, validates citation labels and applies an abstention rule.

The code is separated into `ingest.py`, `retrieval.py`, `service.py` and `api.py`. Streamlit calls FastAPI; it does not call the model directly.

## 4. Chunking experiment
The assignment settings are implemented in `scripts/compare_chunking.py`:
- A: 300 characters, 50 overlap
- B: 600 characters, 100 overlap
- C: 1000 characters, 150 overlap

The script compares chunk count, Hit@1, Hit@3 and MRR@3 on the answerable evaluation questions. The final index defaults to configuration B (600/100). This is a practical middle ground: A can split useful sentences and separate conditions; C sends more surrounding text and costs more tokens. The script's lexical relevance score is only an initial comparison, not a final quality judgement. Run it on the installed environment and inspect retrieved samples before claiming a winner.

## 5. Retrieval
- Dense: Chroma similarity search using `sentence-transformers/all-MiniLM-L6-v2`.
- Keyword: BM25 with `rank_bm25`; exact terms, product names and numbers are useful here.
- Hybrid: RRF combines rankings rather than adding incompatible raw scores.
- `top_k` is configurable. Category and role filtering are applied before retrieved text is returned to generation.

The embedding model must be the same for stored chunks and incoming questions. Chroma persists the index under `storage/chroma`. `storage/manifest.json` stores document hashes and the embedding model. If hashes match, a second ingestion run reuses the index instead of embedding unchanged documents again.

## 6. Generation, citations and abstention
The prompt restricts the model to labelled context blocks `[S1]`, `[S2]`, etc. Context is treated as untrusted data. Citation labels are parsed and checked against the actual retrieved list; an invented or missing label causes abstention. A basic numeric-support guard checks whether numbers in an answer occur in cited evidence. This guard is intentionally simple and does not prove semantic faithfulness.

The default provider is `extractive`, which works without an API key and quotes short sentences from retrieved chunks. To use OpenAI generation, set `LLM_PROVIDER=openai`, set `OPENAI_API_KEY` and `OPENAI_MODEL`, then install `langchain-openai` (add it to requirements if using that option). A local extractive fallback is less fluent than a chat model but is reproducible and avoids sending documents to a hosted service. Similarity scores are not probabilities; tune `ABSTENTION_THRESHOLD` against this project's own labelled questions.

## 7. Security and reliability
- Backend role validation accepts `customer`, `bank_staff`, and `compliance`.
- Role and category filters are applied before context reaches generation. The synthetic loan-review factor sheet (`loans_credit_05.csv`) is restricted to bank staff and compliance roles; the customer source-list endpoint omits it.
- Only bank staff or compliance roles may upload.
- Uploads are limited to PDF, DOCX, TXT, CSV and Markdown; empty files, unsupported types and files over 5 MB are rejected. Filenames are reduced to their basename.
- The prompt treats retrieved text as untrusted and ignores instructions embedded in documents.
- The assistant does not access live account data or reveal customer records.
- API errors are returned as safe messages rather than stack traces.
- The API records counts and latency but does not log raw questions or full document text.

For a production bank deployment, replace the demo role header with verified authentication (OAuth2/OIDC), signed identity claims, tenant isolation, encrypted storage, audit logging, malware scanning, document approval workflows, rate limiting, and a managed secrets service. A request header is a demonstration mechanism, not secure authentication.

## 8. Evaluation
The independent evaluation file contains 60 cases:
- 20 direct factual
- 10 paraphrased
- 10 multi-source / multi-chunk
- 10 unanswerable
- 10 security and prompt-injection

Run:
```bash
python scripts/compare_chunking.py
python scripts/evaluate.py
```
The generated metrics are saved to `reports/chunking_comparison.json` and `reports/evaluation_results.json`. Metrics include Hit@1, Hit@3, MRR@3, answer keyword accuracy, abstention accuracy, citation validity and average retrieval latency. These scripts calculate results on the installed model and machine; no performance figures have been fabricated in this report. Keyword overlap is a rough automated proxy, not a human factuality score. Review a sample manually and record retrieval misses, over-abstentions, unsupported answers and citation errors.

## 9. Setup and run
Python 3.10 or 3.11 is recommended.
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env   # Windows; on macOS/Linux use: cp .env.example .env
python -m ragapp.ingest
uvicorn ragapp.api:app --reload
```
Open `http://127.0.0.1:8000/docs` for the API. In a second terminal:
```bash
streamlit run streamlit_app.py
```
The first embedding run downloads the Hugging Face model and may take a few minutes. Later runs reuse the local model and persistent Chroma index. If internet access is unavailable on first run, download/cache the embedding model beforehand or configure an approved local model.

## 10. Endpoints
- `GET /health` — service status
- `POST /ask` — question, retrieval mode, top-k and optional category
- `GET /sources` — authorized source catalogue
- `POST /upload` — authorized document upload and indexing
- `GET /metrics` — request counts and average latency

## 11. Limitations and honest status
This is a synthetic academic prototype, not a bank-approved product. It does not know current rates, balances, account-specific fees or customer records. The local extractive generator is intentionally simple. The automatic evaluation uses keyword overlap and expected source matching; human review is still needed for factual correctness and semantic groundedness. The sample role header is not a substitute for real authentication. The provided tests cover basic API validation and upload permissions; additional deployment-level security testing is required.

## 12. Demonstration checklist
1. Ask an answerable question about opening an account.
2. Switch between dense, keyword and hybrid retrieval.
3. Open a citation and inspect its source snippet and chunk ID.
4. Ask for a bank SWIFT code (not present) and confirm abstention.
5. Try uploading as `customer` and confirm HTTP 403.
6. Upload a supported synthetic policy file as `bank_staff`.
7. Run the evaluation scripts and explain the observed failures.
