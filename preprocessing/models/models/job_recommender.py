import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def load_model():
    print("🤖 Loading data and building TF-IDF model...")

    df = pd.read_csv("data/processed/jobs_cleaned.csv")

    # Combine text columns
    df['text'] = df.apply(lambda x: ' '.join(x.astype(str)), axis=1)

    tfidf = TfidfVectorizer(
        stop_words='english',
        max_features=5000   # 🔥 LIMIT FEATURES (IMPORTANT)
    )
    tfidf_matrix = tfidf.fit_transform(df['text'])

    print("✅ TF-IDF model ready")
    return df, tfidf_matrix


def recommend_jobs(job_index=0, top_n=5):
    df, tfidf_matrix = load_model()

    # Get vector for ONE job only
    query_vector = tfidf_matrix[job_index]

    # Compute similarity ONLY for this job
    similarity_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()

    # Get top N indices
    top_indices = np.argsort(similarity_scores)[::-1][1:top_n+1]

    print("\n🔝 Recommended Jobs:\n")
    for idx in top_indices:
        print(
            f"Job: {df.iloc[idx]['title']} | "
            f"Company: {df.iloc[idx]['company']} | "
            f"Score: {round(similarity_scores[idx]*100, 2)}%"
        )


if __name__ == "__main__":
    recommend_jobs(job_index=0)
