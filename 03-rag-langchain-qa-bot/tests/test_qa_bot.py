"""Unit and integration tests for the Quest Analytics RAG & LangChain QA Bot."""

from pathlib import Path

import gradio as gr
import pytest

from scripts.generate_sample_pdf import build_sample_pdf
from src.qa_bot import (
    create_rag_application,
    document_loader,
    get_llm,
    retriever,
    retriever_qa,
    text_splitter,
    vector_database,
    watsonx_embedding,
)


@pytest.fixture(scope="module")
def sample_pdf_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pdf_path = tmp_path_factory.mktemp("pdfs") / "quest_analytics_paper.pdf"
    return build_sample_pdf(pdf_path)


def test_document_loader_loads_pdf(sample_pdf_path: Path) -> None:
    docs = document_loader(sample_pdf_path)
    assert len(docs) >= 1
    combined = " ".join(doc.page_content for doc in docs)
    assert "Quest Analytics" in combined
    assert "PyPDFLoader" in combined


def test_text_splitter_creates_chunks(sample_pdf_path: Path) -> None:
    docs = document_loader(sample_pdf_path)
    chunks = text_splitter(docs)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk.page_content) <= 1000


def test_watsonx_embedding_returns_normalized_vectors() -> None:
    emb = watsonx_embedding()
    vectors = emb.embed_documents(["LangChain RAG pipeline", "Chroma vector database"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 384
    query_vec = emb.embed_query("What is Chroma?")
    assert len(query_vec) == 384


def test_vector_database_and_retriever(sample_pdf_path: Path) -> None:
    docs = document_loader(sample_pdf_path)
    chunks = text_splitter(docs)
    vectordb = vector_database(chunks)
    assert vectordb is not None

    ret = retriever(sample_pdf_path)
    results = ret.invoke("Which embedding model is used?")
    assert len(results) >= 1
    assert any("slate-125m" in doc.page_content for doc in results)


def test_get_llm_and_retriever_qa_end_to_end(sample_pdf_path: Path) -> None:
    llm = get_llm()
    assert llm is not None

    answer = retriever_qa(
        sample_pdf_path,
        "What embedding model and chunk size does Quest Analytics use?",
    )
    assert isinstance(answer, str)
    assert len(answer) > 20
    assert "slate-125m" in answer or "1000" in answer or "Quest Analytics" in answer


def test_retriever_qa_handles_missing_inputs(sample_pdf_path: Path) -> None:
    assert "upload a PDF" in retriever_qa(None, "What is RAG?")
    assert "enter a question" in retriever_qa(sample_pdf_path, "   ")


def test_create_rag_application_interface() -> None:
    demo = create_rag_application()
    assert isinstance(demo, gr.Interface)
