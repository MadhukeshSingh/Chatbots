import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain_openai import OpenAIEmbeddings
from rag import ask_question  # Import your RAG query function

# Initialize embeddings
embeddings_model = OpenAIEmbeddings()

# Load CSV
df = pd.read_csv("personality.csv")
df.drop(df.columns[0], axis=1, inplace=True)
df = df.dropna(subset=["Persona", "chat"])

def evaluate_rag(num_samples=50):
    """
    Evaluate chatbot answers against CSV chats using semantic similarity.
    Returns:
        similarities: list of cosine similarity scores (0-1)
        avg_similarity: average similarity
    """
    similarities = []

    # Randomly sample rows
    sample_df = df.sample(num_samples, random_state=42)

    for idx, row in sample_df.iterrows():
        # Use first sentence as query
        question = row["chat"].split(".")[0]
        true_answer = row["chat"]

        # Get model answer
        model_response = ask_question(question)["answer"]

        # Skip if model_response is empty
        if not model_response.strip():
            similarities.append(0)
            continue

        # Compute embeddings
        true_emb = embeddings_model.embed_query(true_answer)
        pred_emb = embeddings_model.embed_query(model_response)

        # Cosine similarity
        sim = cosine_similarity([true_emb], [pred_emb])[0][0]
        similarities.append(sim)

    avg_similarity = np.mean(similarities)
    return similarities, avg_similarity
