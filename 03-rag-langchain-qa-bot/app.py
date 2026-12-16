"""Launch the Quest Analytics RAG & LangChain QA Bot Gradio web application."""

from src.qa_bot import create_rag_application


if __name__ == "__main__":
    app = create_rag_application()
    app.launch(server_name="127.0.0.1", server_port=7860)
