import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(
    page_title="Intelligent Job Recommendation System",
    layout="wide"
)

# ----------------------------------
# LOAD DATA
# ----------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/jobs_cleaned.csv")
    df = df.dropna(subset=["title"])
    df["title"] = df["title"].astype(str)
    df["company"] = df["company"].astype(str)
    df["location"] = df["location"].astype(str)
    return df

df = load_data()

# ----------------------------------
# DOMAIN CLASSIFICATION
# ----------------------------------
def get_domain(title):
    t = title.lower()
    if any(k in t for k in ["engineer", "developer", "software", "data"]):
        return "Engineering / IT"
    if any(k in t for k in ["nurse", "health", "medical"]):
        return "Healthcare"
    if any(k in t for k in ["marketing", "seo", "content"]):
        return "Marketing"
    if any(k in t for k in ["manager", "hr", "operations"]):
        return "Management"
    return "Others"

df["domain"] = df["title"].apply(get_domain)

# ----------------------------------
# LOAD BERT MODEL
# ----------------------------------
@st.cache_resource
def load_bert():
    return SentenceTransformer("all-MiniLM-L6-v2")

bert_model = load_bert()

# ----------------------------------
# SKILL DICTIONARY (CUSTOMIZE IF NEEDED)
# ----------------------------------
SKILL_LIST = [
    "python", "java", "sql", "excel", "machine learning",
    "deep learning", "nlp", "aws", "docker", "kubernetes",
    "power bi", "tableau", "data analysis", "react",
    "node", "html", "css", "tensorflow", "pandas",
    "numpy", "communication", "management"
]

# ----------------------------------
# SKILL EXTRACTION FUNCTION
# ----------------------------------
def extract_skills(text):
    text = text.lower()
    found_skills = []
    for skill in SKILL_LIST:
        if re.search(r"\b" + re.escape(skill) + r"\b", text):
            found_skills.append(skill)
    return list(set(found_skills))

# ----------------------------------
# UI HEADER
# ----------------------------------
st.title("💼 Intelligent Job Recommendation System")
st.markdown("### 🧠 NLP-Based Skill Extraction & Gap Analysis")

# ----------------------------------
# SIDEBAR FILTERS
# ----------------------------------
st.sidebar.header("🔍 Filters")

domain = st.sidebar.selectbox(
    "Select Domain",
    ["All"] + sorted(df["domain"].unique())
)

limit = st.sidebar.slider("Number of Jobs", 5, 50, 10)

filtered_df = df.copy()

if domain != "All":
    filtered_df = filtered_df[filtered_df["domain"] == domain]

# ----------------------------------
# RESUME INPUT
# ----------------------------------
st.markdown("## 📄 Resume Analysis")

resume_text = st.text_area(
    "Paste your resume here",
    height=200
)

if resume_text.strip():

    resume_skills = extract_skills(resume_text)

    st.markdown("### 🛠 Extracted Resume Skills")
    st.write(resume_skills if resume_skills else "No predefined skills found.")

    st.markdown("## 🎯 Job Recommendations with Skill Gap Analysis")

    job_texts = (
        filtered_df["title"] + " " +
        filtered_df["company"] + " " +
        filtered_df["location"]
    ).tolist()

    job_embeddings = bert_model.encode(job_texts)
    resume_embedding = bert_model.encode([resume_text])

    scores = cosine_similarity(resume_embedding, job_embeddings)[0]
    filtered_df["match_score"] = scores * 100

    top_jobs = filtered_df.sort_values(
        "match_score", ascending=False
    ).head(limit)

    for _, row in top_jobs.iterrows():

        job_text = row["title"] + " " + row["company"] + " " + row["location"]
        job_skills = extract_skills(job_text)

        matched_skills = list(set(resume_skills) & set(job_skills))
        missing_skills = list(set(job_skills) - set(resume_skills))

        st.markdown(f"""
        **{row['title']}**  
        🏢 {row['company']}  
        📍 {row['location']}  
        🎯 Match Score: **{row['match_score']:.2f}%**
        """)

        st.markdown(f"✅ Matched Skills: {matched_skills if matched_skills else 'None'}")
        st.markdown(f"❌ Missing Skills: {missing_skills if missing_skills else 'None'}")

        st.markdown("---")

# ----------------------------------
# FOOTER
# ----------------------------------
st.markdown("---")
st.markdown(
    "🚀 Enhanced with NLP-based Skill Extraction & Intelligent Skill Gap Analysis"
)