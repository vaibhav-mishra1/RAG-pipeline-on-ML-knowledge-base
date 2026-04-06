# RAG System — Machine Learning Knowledge Base

A complete Retrieval-Augmented Generation (RAG) pipeline with an evaluation framework.

---

## What This Project Does

This system lets you ask questions about documents and get accurate, grounded answers powered by an LLM.

Instead of asking a general-purpose AI (which might hallucinate), this system:
1. **Finds** the most relevant paragraphs from your documents
2. **Shows** those paragraphs to the LLM as context
3. **Gets** a factually grounded answer

---

## A Short Demonstration Video

A short video (5 minutes) demonstrating application's functionality, showcasing the scraping process, LLM interaction, and the final output.

`https://drive.google.com/file/d/1L4K7xzL65PvatT2pUKLom9PoiNsNnFRl/view?usp=sharing`

## Pipeline Flow

```
Your Documents (PDF / TXT)
        ↓
  [Step 1] document_loader.py   → Read files from data/docs/
        ↓
  [Step 2] chunker.py           → Split into ~600-character chunks
        ↓
  [Step 3] embedder.py          → Convert chunks → 384-dim vectors
        ↓
  [Step 4] vector_store.py      → Save vectors to ChromaDB (persists to disk)
        ↓
        ← User asks a question ←
        ↓
  [Step 5] retriever.py         → Embed the query, find top-3 similar chunks
        ↓
  [Step 6] llm.py (OpenRouter)  → Send context + question → get answer
        ↓
  [Eval]   evaluator.py         → Score with cosine similarity + keyword overlap
```

---

## Folder Structure

```
rag_project/
├── main.py                         ← Run this to start the system
├── requirements.txt                ← All Python packages needed
├── .env                            ← Add your API key
│
├── data/
│   ├── docs/                       ← Put your documents here (PDF or TXT)
│   │   ├── 01_machine_learning_basics.txt
│   │   ├── 02_neural_networks.txt
│   │   ├── 03_nlp_overview.txt
│   │   ├── 04_model_evaluation.txt
│   │   ├── 05_rag_explained.txt
│   │   ├── 06_feature_engineering.txt
│   │   └── 07_classical_algorithms.txt
│   └── vector_store/               ← ChromaDB saves here automatically
│
├── src/                            ← One file per pipeline step
│   ├── document_loader.py          ← Step 1
│   ├── chunker.py                  ← Step 2
│   ├── embedder.py                 ← Step 3
│   ├── vector_store.py             ← Step 4
│   ├── retriever.py                ← Step 5
│   └── llm.py                      ← Step 6 (OpenRouter API)
│
└── evaluation/
    ├── qa_dataset.py               ← 13 question-answer pairs
    ├── evaluator.py                ← Metrics: cosine similarity, keyword overlap
    ├── run_evaluation.py           ← Script to evaluate all questions
    └── results.json                ← Auto-generated after running evaluation
```

---

## Setup Instructions

### 1. Install packages

```bash
pip install -r requirements.txt
```

### 2. Set up your OpenRouter API key

```bash
# create .env file
# set 3 parameters:
      'OPENROUTER_API_KEY,
      OPENROUTER_MODEL,
      OPENROUTER_APP_NAME' #optional
# OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxx
```

**How to get an OpenRouter API key:**
1. Go to [https://openrouter.ai](https://openrouter.ai) and sign up
2. Go to [https://openrouter.ai/keys](https://openrouter.ai/keys) → Create Key
3. Paste the key into your `.env` file

### 3. Test the API connection

```bash
python main.py --test-llm
```

You should see: `✓ OpenRouter is working!`

### 4. Run the full pipeline

```bash
python main.py
```

This will:
- Load all 7 documents from `data/docs/`
- Split them into chunks
- Generate embeddings (downloads ~80MB model on first run)
- Store in ChromaDB
- Start an interactive Q&A session

### 5. Run the evaluation

```bash
# Evaluate all 13 questions
python evaluation/run_evaluation.py

# Evaluate just the first 3 (quick test)
python evaluation/run_evaluation.py --n 3

# Show the human evaluation rubric after each answer
python evaluation/run_evaluation.py --human
```

---

## Example Questions to Try

```
What are the three main types of machine learning?
What is overfitting and how is it prevented?
How does backpropagation work?
What is the difference between precision and recall?
What are the stages of a RAG pipeline?
What is one-hot encoding?
How does Random Forest differ from a single Decision Tree?
```

---

## Evaluation Framework

### Quantitative Metrics (automated)

| Metric | What it measures | Good score |
|--------|-----------------|------------|
| Cosine Similarity | Semantic similarity between generated and expected answer | > 0.60 |
| Keyword Overlap | Fraction of expected key terms present in the answer | > 0.60 |
| Retrieval Accuracy | Whether the correct source document was retrieved | > 0.70 |

### Qualitative Metrics (human, 1–5 scale)

Run with `--human` flag to get a rubric for:
- **Coherence** — Is the answer logically structured and clear?
- **Completeness** — Does it cover all key points?
- **Factual Correctness** — Is the information accurate?

---

## Useful Commands

```bash
# Start fresh (re-embed all documents)
python main.py --reindex

# Test LLM connection only
python main.py --test-llm

# Quick evaluation (first 3 questions only)
python evaluation/run_evaluation.py --n 3

# Full evaluation with human rubric
python evaluation/run_evaluation.py --human

# Test individual components
python src/document_loader.py   # Test loading
python src/chunker.py           # Test splitting
python src/embedder.py          # Test embeddings
python src/llm.py               # Test OpenRouter
```

---

## Adding Your Own Documents

1. Drop your PDF or TXT files into `data/docs/`
2. Run `python main.py --reindex` to re-embed everything
3. Ask questions about your new documents

---

## Changing the LLM Model

Edit `.env`:

```
# Free models on OpenRouter:
OPENROUTER_MODEL=google/gemma-2-9b-it:free
OPENROUTER_MODEL=meta-llama/llama-3-8b-instruct:free
OPENROUTER_MODEL=mistralai/mistral-7b-instruct
```

Browse all models at [https://openrouter.ai/models](https://openrouter.ai/models)

---

## Tech Stack

| Component | Library | Why |
|-----------|---------|-----|
| Document loading | LangChain (`PyPDFLoader`, `TextLoader`) | Handles PDFs and TXT cleanly |
| Text splitting | LangChain `RecursiveCharacterTextSplitter` | Splits at natural boundaries |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Free, local, fast, 384-dim |
| Vector DB | ChromaDB | Simple, local, persistent |
| LLM | OpenRouter API (via `requests`) | Access to many models, one key |
| Evaluation | `scikit-learn`, `numpy` | Cosine similarity, metrics |
