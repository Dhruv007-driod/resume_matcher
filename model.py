import pandas as pd
from utils import clean_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def match_jobs(resume_text):

    jobs = pd.read_csv("data/jobs.csv")

    resume_clean = clean_text(resume_text)
    jobs["clean_description"] = jobs["description"].apply(clean_text)

    corpus = jobs["clean_description"].tolist()
    corpus.append(resume_clean)

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    resume_vector = tfidf_matrix[-1]
    job_vectors = tfidf_matrix[:-1]

    scores = cosine_similarity(resume_vector, job_vectors)[0]

    jobs["score"] = scores * 100

    # -------------------------
    # 🔥 MISSING SKILLS LOGIC
    # -------------------------
    resume_words = set(resume_clean.split())

    def missing_skills(job_text):
        job_words = set(job_text.split())
        return list(job_words - resume_words)

    jobs["missing_skills"] = jobs["clean_description"].apply(missing_skills)

    return jobs.sort_values(by="score", ascending=False)