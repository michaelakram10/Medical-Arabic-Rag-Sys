import pandas as pd
from src.rag_pipeline import MedicalRAG  # Make sure this points to your upgraded pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

# --- 1. Prepare Data ---
# Load your full dataset
full_df = pd.read_csv("data\Train.xlsx - Sheet1.csv")

# We can't have nulls in a stratified split
full_df.dropna(subset=['q_body', 'a_body', 'category'], inplace=True)


# Split the data: 99% for the RAG knowledge base, 1% for testing
# We use stratify to ensure categories are represented proportionally in the test set
rag_data, test_data = train_test_split(full_df, test_size=0.01, random_state=42, stratify=full_df['category'])

# Save the data for the RAG pipeline (the 99%)
rag_data_path = "data/rag_knowledge_base.csv"
rag_data.to_csv(rag_data_path, index=False)


# --- 2. Initialize RAG using ONLY the training data ---
print("Initializing RAG pipeline with the knowledge base...")
# IMPORTANT: Initialize the RAG with the training data, not the full data
rag_pipeline = MedicalRAG(
    data_path='data\Train.xlsx - Sheet1.csv',
    index_path='data\medical_rag.index'
)


# --- 3. Run Evaluation ---
print(f"Running evaluation on {len(test_data)} test samples...")
hit_rate_at_5 = 0
reciprocal_ranks = []
predicted_categories = []
true_categories = []

# Use tqdm for a progress bar
for i, row in tqdm(test_data.iterrows(), total=len(test_data)):
    query = row['q_body']
    true_answer_body = row['a_body']
    true_category = row['category']

    # Retrieve documents for the query
    retrieved_docs = rag_pipeline.retrieve(query, k=5)

    # --- Calculate Hit Rate & MRR ---
    retrieved_answers = retrieved_docs['a_body'].tolist()
    if true_answer_body in retrieved_answers:
        hit_rate_at_5 += 1
        # Find the rank of the true answer for MRR
        rank = retrieved_answers.index(true_answer_body) + 1
        reciprocal_ranks.append(1 / rank)
    else:
        reciprocal_ranks.append(0)

    # --- For Classification Matrix ---
    # We'll take the category of the top retrieved document as the "prediction"
    predicted_category = retrieved_docs['category'].iloc[0]
    predicted_categories.append(predicted_category)
    true_categories.append(true_category)


# --- 4. Display Results ---
print("\n--- Retrieval Evaluation Results ---")
final_hit_rate = hit_rate_at_5 / len(test_data)
mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
print(f"✅ Hit Rate @ 5: {final_hit_rate:.2%}")
print(f"✅ Mean Reciprocal Rank (MRR): {mrr:.4f}")


print("\n--- Category Classification Evaluation Results ---")
# Generate and print the classification report
report = classification_report(true_categories, predicted_categories, zero_division=0)
print(report)

# Generate and save the Confusion Matrix
print("Generating confusion matrix heatmap...")
cm = confusion_matrix(true_categories, predicted_categories, labels=rag_pipeline.data['category'].unique())
plt.figure(figsize=(15, 12))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=rag_pipeline.data['category'].unique(), yticklabels=rag_pipeline.data['category'].unique())
plt.xlabel("Predicted Category")
plt.ylabel("True Category")
plt.title("Category Retrieval Confusion Matrix")
plt.savefig("confusion_matrix.png")
print("Confusion matrix saved to confusion_matrix.png")