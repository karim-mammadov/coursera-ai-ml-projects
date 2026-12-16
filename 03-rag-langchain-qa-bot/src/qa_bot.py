"""QA Bot leveraging LangChain, Chroma, IBM watsonx.ai (with local fallback), and Gradio."""

from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any, List, Optional

import gradio as gr
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.llms import LLM
from langchain_ibm import WatsonxEmbeddings, WatsonxLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter


WATSONX_URL = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID", "")
WATSONX_APIKEY = os.getenv("WATSONX_APIKEY", "")


def _has_watsonx_credentials() -> bool:
    """Return True when IBM watsonx.ai credentials are configured."""
    return bool(WATSONX_APIKEY and WATSONX_PROJECT_ID)


class LocalHashedEmbeddings(Embeddings):
    """Deterministic local n-gram hashed embeddings for offline Chroma similarity search."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _embed_text(self, text: str) -> List[float]:
        vec = [0.0] * self.dimension
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vec
        features = list(tokens) + [
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        ]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of document chunks."""
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        return self._embed_text(text)


class ExtractiveContextLLM(LLM):
    """Offline LangChain LLM that answers questions directly from retrieved RAG context."""

    max_sentences: int = 3

    @property
    def _llm_type(self) -> str:
        return "extractive_context_llm"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> str:
        question = ""
        context = prompt

        q_match = re.search(r"Question:\s*(.+?)(?:\nHelpful Answer:|\Z)", prompt, re.DOTALL)
        if q_match:
            question = q_match.group(1).strip()

        c_match = re.search(r"Context:\s*(.+?)\n\s*Question:", prompt, re.DOTALL)
        if c_match:
            context = c_match.group(1).strip()
        elif "Use the following pieces of context" in prompt:
            parts = prompt.split("\n\n", 1)
            if len(parts) == 2:
                context = parts[1].split("Question:")[0].strip()

        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", context))
            if len(s.strip()) > 20
        ]
        if not sentences:
            return context.strip() or "No relevant information found in the uploaded document."

        q_tokens = set(re.findall(r"[a-z0-9]+", question.lower())) - {
            "what", "is", "are", "the", "a", "an", "in", "of", "to", "for",
            "how", "why", "which", "does", "do", "used", "using", "this",
        }

        scored = []
        for idx, sentence in enumerate(sentences):
            s_tokens = set(re.findall(r"[a-z0-9]+", sentence.lower()))
            overlap = len(q_tokens & s_tokens) if q_tokens else 0
            scored.append((overlap, -idx, sentence))

        scored.sort(reverse=True)
        top_sentences = [s for _, _, s in scored[: self.max_sentences]]
        return " ".join(top_sentences)


def get_llm() -> Any:
    """Initialize and return the LLM used to generate answers."""
    if _has_watsonx_credentials():
        model_id = os.getenv("WATSONX_LLM_MODEL", "mistralai/mistral-small-3-1-24b-instruct-2503")
        parameters = {
            "decoding_method": "greedy",
            "max_new_tokens": 512,
            "temperature": 0.2,
        }
        return WatsonxLLM(
            model_id=model_id,
            url=WATSONX_URL,
            apikey=WATSONX_APIKEY,
            project_id=WATSONX_PROJECT_ID,
            params=parameters,
        )
    return ExtractiveContextLLM()


def document_loader(file: str | Path) -> List[Document]:
    """Load a PDF file into LangChain Document objects using PyPDFLoader."""
    if isinstance(file, (str, Path)):
        file_path = str(file)
    else:
        file_path = str(getattr(file, "name", file))
    loader = PyPDFLoader(file_path)
    return loader.load()


def text_splitter(data: List[Document]) -> List[Document]:
    """Split loaded documents into smaller chunks for LLM and embedding processing."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return splitter.split_documents(data)


def watsonx_embedding() -> Embeddings:
    """Return the IBM watsonx embedding model (or local deterministic fallback)."""
    if _has_watsonx_credentials():
        embed_params = {
            "truncate_input_tokens": 3,
            "return_options": {"input_text": True},
        }
        return WatsonxEmbeddings(
            model_id="ibm/slate-125m-english-rtrvr-v2",
            url=WATSONX_URL,
            apikey=WATSONX_APIKEY,
            project_id=WATSONX_PROJECT_ID,
            params=embed_params,
        )
    return LocalHashedEmbeddings()


def vector_database(chunks: List[Document]) -> Chroma:
    """Create a Chroma vector database from document chunks."""
    embedding_model = watsonx_embedding()
    return Chroma.from_documents(chunks, embedding_model)


def retriever(file: str | Path) -> Any:
    """Load, split, embed, index a PDF, and return a Chroma retriever."""
    splits = document_loader(file)
    chunks = text_splitter(splits)
    vectordb = vector_database(chunks)
    return vectordb.as_retriever(search_kwargs={"k": min(4, max(1, len(chunks)))})


def retriever_qa(file: Optional[str | Path], query: str) -> str:
    """Answer a user query grounded in the uploaded PDF using RetrievalQA."""
    if not file:
        return "Please upload a PDF file first."
    if not query or not query.strip():
        return "Please enter a question."

    llm = get_llm()
    retriever_obj = retriever(file)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever_obj,
        return_source_documents=False,
    )
    response = qa_chain.invoke(query.strip())
    if isinstance(response, dict):
        return str(response.get("result", response))
    return str(response)


def create_rag_application() -> gr.Interface:
    """Build the Gradio interface for the Quest Analytics RAG QA Bot."""
    return gr.Interface(
        fn=retriever_qa,
        flagging_mode="never",
        inputs=[
            gr.File(
                label="Upload PDF File",
                file_count="single",
                file_types=[".pdf"],
                type="filepath",
            ),
            gr.Textbox(
                label="Input Query",
                lines=2,
                placeholder="Type your question here...",
            ),
        ],
        outputs=gr.Textbox(label="Output", lines=6),
        title="Quest Analytics — RAG & LangChain QA Bot",
        description=(
            "Upload a PDF document and ask any question. The assistant uses LangChain "
            "(PyPDFLoader, RecursiveCharacterTextSplitter, Chroma vector store, RetrievalQA) "
            "and IBM watsonx embeddings/LLM to answer from your document."
        ),
    )
