import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- DOMAIN CLASSIFICATION ----------------
def get_domain(title):
    # SAFETY FIX: convert NaN / non-string to string
    title = str(title).lower()

    if any(word in title for word in ["engineer", "developer", "programmer", "software"]):
        return "engineering"
    elif any(word in title for word in ["nurse", "healthcare", "medical", "clinical"]):
        return "healthcare"
    elif any(word in title for word in ["manager", "project manager", "management"]):
        return "management"
    elif any(word in title for word in ["marketing", "seo", "influencer", "digital"]):
        return "marketing"
    elif any(word in title for word in ["analyst", "data", "business analyst"]):
        return "analytics"
    else:
        return "other"


# ---------------- LOAD DATA ----------------
def load_data():
    print("🤖 Loading job data...")

    df = pd.read_csv("data/processed/jobs_cleaned.csv")

    # Drop rows with missing titles (extra safety)
    df = df.dropna(subset=["title"])

    # Combine text columns safely
    df["text"] = df.apply(lambda x: " ".join(x.astype(str)), axis=1)

    # Assign domain safely
    df["domain"] = df["title"].apply(get_domain)

    print("✅ Data loaded and domains assigned")
    return df.reset_index(drop=True)


# ---------------- JOB RECOMMENDATION ----------------
def recommend_jobs(job_index=0, top_n=5):
    df = load_data()

    # Validate index
    if job_index >= len(df):
        print("❌ Invalid job index")
        return

    selected_job = df.iloc[job_index]
    selected_domain = selected_job["domain"]

    print(f"\n📌 Selected Job")
    print(f"Title   : {selected_job['title']}")
    print(f"Company : {selected_job['company']}")
    print(f"Domain  : {selected_domain}")

    # Filter by domain
    domain_df = df[df["domain"] == selected_domain].reset_index(drop=True)

    if len(domain_df) <= 1:
        print("\n⚠️ Not enough jobs in this domain to recommend.")
        return

    # TF-IDF only on same-domain jobs
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(domain_df["text"])

    # Query vector = selected job within domain
    query_vector = tfidf_matrix[0]

    similarity_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    top_indices = np.argsort(similarity_scores)[::-1][1:top_n + 1]

    print(f"\n🔝 Recommended Jobs (Domain: {selected_domain})\n")

    for idx in top_indices:
        print(
            f"Job: {domain_df.iloc[idx]['title']} | "
            f"Company: {domain_df.iloc[idx]['company']} | "
            f"Score: {round(similarity_scores[idx] * 100, 2)}%"
        )


# ---------------- MAIN ----------------
if __name__ == "__main__":
    recommend_jobs(job_index=0)
