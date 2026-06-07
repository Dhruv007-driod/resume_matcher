from flask import Flask, render_template, request
from model import match_jobs
import PyPDF2

app = Flask(__name__)

def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    resume_file = request.files["resume"]

    # PDF extraction
    resume_text = extract_text_from_pdf(resume_file)

    results = match_jobs(resume_text)
    top_results = results[["title", "score","missing_skills"]].head(3)

    return render_template(
        "index.html",
        tables=top_results.to_html(index=False)
    )


if __name__ == "__main__":
    app.run(debug=True)