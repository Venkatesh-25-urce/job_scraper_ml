import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def resume_job_match(top_n=5):
    # Load jobs
    df = pd.read_csv("data/processed/jobs_cleaned.csv")
    df['text'] = df.apply(lambda x: ' '.join(x.astype(str)), axis=1)

    # Load resume
    with open("data/resumes/sample_resume.txt", "r", encoding="utf-8") as f:
        resume_text = f.read()

    # TF-IDF (resume + jobs together)
    corpus = df['text'].tolist()
    corpus.insert(0, resume_text)

    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    vectors = tfidf.fit_transform(corpus)

    resume_vector = vectors[0]
    job_vectors = vectors[1:]

    similarities = cosine_similarity(resume_vector, job_vectors).flatten()

    top_indices = np.argsort(similarities)[::-1][:top_n]

    print("\n📄 Resume ↔ Job Match Results:\n")
    for idx in top_indices:
        print(
            f"Job: {df.iloc[idx]['title']} | "
            f"Company: {df.iloc[idx]['company']} | "
            f"Match: {round(similarities[idx]*100, 2)}%"
        )


if __name__ == "__main__":
    resume_job_match()
