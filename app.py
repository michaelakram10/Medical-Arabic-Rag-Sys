import streamlit as st
from src.rag_pipeline import MedicalRAG
import os

st.title("🩺 Arabic Medical RAG System")

@st.cache_resource
def load_rag_pipeline():
    """
    Loads the RAG pipeline.
    This function is cached to avoid reloading the model and index on every rerun.
    """
    # Define the paths for your data and FAISS index
    data_file_path = 'data/Train.xlsx - Sheet1.csv'
    index_file_path = 'data\medical_rag.index'

    # Check if the data file exists
    if not os.path.exists(data_file_path):
        st.error(f"Error: Data file not found at '{data_file_path}'. "
                 "Please ensure it's in the correct 'data' directory.")
        st.stop() # Stop the app execution if file is missing

    # Check if the FAISS index file exists
    if not os.path.exists(index_file_path):
        st.error(f"Error: FAISS index file not found at '{index_file_path}'. "
                 "Please ensure it's in the same directory as your app.py or provide the full path.")
        st.stop() # Stop the app execution if file is missing

    # Initialize MedicalRAG with both data_path and index_path
    return MedicalRAG(data_path=data_file_path, index_path=index_file_path)

# Load the RAG pipeline
rag_pipeline = load_rag_pipeline()

st.write("Ask a medical question in Arabic, and I will do my best to answer. 💬")

query = st.text_input("Your question:")

if st.button("Get Answer"):
    if query:
        with st.spinner("Finding the best answer... ⏳"):
            try:
                answer = rag_pipeline.answer(query)
                st.success("Here is the answer: ✅")
                st.write(answer)
            except Exception as e:
                st.error(f"An error occurred while getting the answer: {e}")
    else:
        st.warning("Please enter a question. ⚠️")

