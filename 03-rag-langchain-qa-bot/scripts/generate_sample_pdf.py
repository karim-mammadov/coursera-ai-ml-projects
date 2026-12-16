"""Generate a sample scientific research PDF for Quest Analytics RAG QA Bot testing."""

from pathlib import Path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def build_sample_pdf(output_path: Path) -> Path:
    """Create a multi-paragraph research PDF for Quest Analytics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output_path), pagesize=LETTER)
    styles = getSampleStyleSheet()
    story = []

    sections = [
        ("Quest Analytics Research Report: Retrieval-Augmented Generation (RAG) Systems", "Title"),
        ("Abstract", "Heading2"),
        (
            "Quest Analytics processes large volumes of scientific literature every week. "
            "To accelerate research productivity and decision-making, our engineering team "
            "designed a Retrieval-Augmented Generation (RAG) assistant built with LangChain, "
            "IBM watsonx.ai foundation models, Chroma vector storage, and a Gradio web interface. "
            "By grounding large language model (LLM) responses in retrieved document chunks, "
            "the system reduces hallucinations and provides verifiable, domain-specific answers.",
            "BodyText",
        ),
        ("1. Document Loading and Text Splitting", "Heading2"),
        (
            "Scientific papers are ingested in PDF format using LangChain's PyPDFLoader. "
            "Because full research papers exceed the context window of most foundation models, "
            "loaded documents are partitioned into smaller overlapping chunks using "
            "RecursiveCharacterTextSplitter with a chunk size of 1000 characters and a chunk "
            "overlap of 200 characters. Overlapping chunks preserve semantic continuity across "
            "paragraph boundaries.",
            "BodyText",
        ),
        ("2. Embedding Generation and Vector Storage", "Heading2"),
        (
            "Each text chunk is converted into a dense numerical vector representation using "
            "IBM watsonx embeddings (ibm/slate-125m-english-rtrvr-v2) via WatsonxEmbeddings "
            "from langchain_ibm. These vectors are indexed in a Chroma vector database, "
            "enabling fast cosine-similarity search when a researcher submits a natural-language query.",
            "BodyText",
        ),
        ("3. Retriever and Question-Answering Pipeline", "Heading2"),
        (
            "The Chroma vector store is converted into a retriever using vectordb.as_retriever(). "
            "At query time, the retriever fetches the top-k most relevant document chunks and "
            "passes them to a RetrievalQA chain backed by the LLM initialized in get_llm(). "
            "Researchers interact with the assistant through a Gradio UI featuring a gr.File() "
            "PDF uploader, a gr.Textbox() query input, and a gr.Textbox() answer output.",
            "BodyText",
        ),
        ("4. Key Findings", "Heading2"),
        (
            "In internal Quest Analytics benchmarks across 120 scientific PDFs, the RAG pipeline "
            "reduced literature review time by 64% and achieved 92% factual consistency on "
            "domain-specific technical questions compared to ungrounded zero-shot prompting.",
            "BodyText",
        ),
    ]

    for text, style_name in sections:
        story.append(Paragraph(text, styles[style_name]))
        story.append(Spacer(1, 10))

    doc.build(story)
    return output_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "sample_docs" / "quest_analytics_paper.pdf"
    created = build_sample_pdf(out)
    print(f"Created sample PDF: {created}")
