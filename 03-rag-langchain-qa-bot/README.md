# Quest Analytics — RAG & LangChain QA Bot

Final Project for IBM Generative AI Engineering Course 16 (*Project: Generative AI Applications with RAG and LangChain*).

## Overview

This application implements a full Retrieval-Augmented Generation (RAG) question-answering bot for **Quest Analytics** using:

1. **Document Loading**: `PyPDFLoader` (`langchain_community.document_loaders`)
2. **Text Splitting**: `RecursiveCharacterTextSplitter` (`langchain_text_splitters`)
3. **Embeddings**: `WatsonxEmbeddings` (`ibm/slate-125m-english-rtrvr-v2` via `langchain_ibm`) with a deterministic local n-gram embedding fallback for offline verification
4. **Vector Store**: `Chroma` (`langchain_community.vectorstores`)
5. **Retriever**: `vectordb.as_retriever()`
6. **QA Chain & UI**: `RetrievalQA` + `gr.Interface` with `gr.File()` and `gr.Textbox()`

## Project Structure

```text
ibm-rag-langchain-qa-bot/
├── app.py                        # Gradio web app entry point
├── requirements.txt
├── scripts/
│   └── generate_sample_pdf.py    # Generates sample_docs/quest_analytics_paper.pdf
├── src/
│   ├── __init__.py
│   └── qa_bot.py                 # Core RAG pipeline & Gradio UI
└── tests/
    └── test_qa_bot.py            # Pytest unit & integration tests
```

## Setup & Usage

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/generate_sample_pdf.py
pytest -v
python app.py
```

Set `WATSONX_APIKEY`, `WATSONX_PROJECT_ID`, and optionally `WATSONX_URL` to use live IBM watsonx.ai models. When unset, the app uses a local deterministic embedding and extractive context LLM fallback so the full LangChain + Chroma + Gradio pipeline runs locally end-to-end.
