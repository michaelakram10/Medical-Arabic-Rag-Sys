# Arabic Medical RAG System

This project is a Retrieval-Augmented Generation (RAG) system for answering medical questions in Arabic. It uses a sentence transformer for embeddings, FAISS for vector search, and a T5 model for text generation. The application is deployed with Streamlit.

## Project Structure

- `data/`: Contains the medical dataset.
- `notebooks/`: Jupyter notebooks for exploration.
- `src/`: Source code for the RAG pipeline.
- `app.py`: The Streamlit application.
- `requirements.txt`: Python dependencies.

## How to Run

1. Install the dependencies:
   ```bash
   pip install -r requirements.txt