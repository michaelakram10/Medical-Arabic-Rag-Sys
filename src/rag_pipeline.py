import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import google.generativeai as genai
import os
import torch # Import torch to check for CUDA availability

class MedicalRAG:
    def __init__(self, data_path, index_path, top_k=3):
        """
        Initializes the MedicalRAG pipeline.

        Args:
            data_path (str): Path to the CSV file containing the knowledge base.
            index_path (str): Path to the FAISS index file.
            top_k (int): Number of top similar documents to retrieve.
        """
        self.top_k = top_k

        # Configure the Google Generative AI API key
        # IMPORTANT: Replace "YOUR_GOOGLE_API_KEY" with your actual Google API Key.
        # You can get one from Google AI Studio: https://aistudio.google.com/app/apikey
        genai.configure(api_key="AIzaSyC7UsE8wC68hRnNZVcQtoIChkB4T3kVc-I") # <--- ADD THIS LINE AND REPLACE THE PLACEHOLDER

        # Determine the device for the embedding model
        # Check if CUDA is available and use it, otherwise fall back to CPU
        embedding_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device for embedding model: {embedding_device}")

        # Initialize the SentenceTransformer model for embeddings
        self.embedding_model = SentenceTransformer('intfloat/multilingual-e5-large', device=embedding_device)

        # Load the FAISS index
        try:
            self.index = faiss.read_index(index_path)
            print(f"FAISS index loaded successfully from {index_path}")
        except Exception as e:
            print(f"Error loading FAISS index from {index_path}: {e}")
            raise # Re-raise the exception to stop initialization if index is critical

        # Load your DataFrame
        try:
            self.df = pd.read_csv(data_path)
            print(f"Data loaded successfully from {data_path}")
        except FileNotFoundError:
            print(f"Error: Data file not found at '{data_path}'.")
            raise # Re-raise the exception to stop initialization if data is critical
        except Exception as e:
            print(f"Error loading data from {data_path}: {e}")
            raise # Re-raise other exceptions during data loading

        # Initialize the Generative Model with a supported model name
        # 'gemini-2.5-flash-preview-05-20' is a good balance of speed and quality.
        self.generative_model = genai.GenerativeModel('gemini-2.5-flash-preview-05-20')
        print("Generative model initialized.")

    def answer(self, query):
        """
        Generates an answer to a medical question using the RAG pipeline.

        Args:
            query (str): The user's medical question in Arabic.

        Returns:
            str: The generated answer.
        """
        # 1. Embed the user's query
        # The e5 model expects a 'query: ' prefix for queries.
        query_embedding = self.embedding_model.encode(
            ["query: " + query],
            convert_to_numpy=True
        )

        # 2. Perform similarity search on the FAISS index
        # D: Distances, I: Indices of the nearest neighbors
        D, I = self.index.search(query_embedding, self.top_k)

        # 3. Retrieve the actual text content (context) from the DataFrame
        retrieved_passages = []
        for idx in I[0]: # I[0] contains the indices for the first (and only) query
            if 0 <= idx < len(self.df): # Ensure index is within bounds
                retrieved_passages.append(self.df.loc[idx, 'a_body'])
            else:
                print(f"Warning: Index {idx} out of bounds for DataFrame. Skipping.")

        # Combine retrieved passages into a single context string
        # You can adjust the separator or format as needed
        context = "\n\n".join(retrieved_passages)

        if not context:
            return "I could not find relevant information in the knowledge base to answer your question. Please try rephrasing."

        # 4. Construct the prompt for the generative model
        # Provide clear instructions and the retrieved context
        prompt = f"""Based on the following medical context, answer the question in Arabic.
If the context does not contain enough information to answer the question, state that you cannot answer based on the provided information.

Context:
{context}

Question: {query}

Answer:
"""
        # 5. Generate the answer using the generative model
        try:
            response = self.generative_model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"An error occurred during text generation: {e}"

