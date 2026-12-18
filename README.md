# 📚 ResearchRadar AI
### AI-Powered Research Paper Recommendation & Citation Analysis System

ResearchRadar AI is an interactive academic research analytics application designed to help researchers discover relevant research papers, explore academic topics, identify similar publications, and analyze citation patterns using Machine Learning and Natural Language Processing.

🔗 **Live Application:** https://researchradar-ai-keczxbwchnjr2u52agnrpf.streamlit.app/

## 🚀 Project Overview

The application uses a dataset of 10,000 research papers from the AMiner DBLP dataset. It applies TF-IDF vectorization and cosine similarity to recommend research papers based on their textual content.

## ✨ Key Features

- **Research Overview:** Displays total papers, research domains, average citations, and publication trends.
- **Paper Explorer:** Search and filter research papers by title and publication year.
- **AI Paper Recommendations:** Recommends similar research papers using TF-IDF and cosine similarity.
- **Citation Analysis:** Visualizes highly cited papers and citation distributions.

## 🛠️ Technologies Used

- Python
- Pandas
- SQLite
- Streamlit
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- Plotly
- Natural Language Processing (NLP)

## 📂 Project Structure

```text
ResearchRadar-AI/
│
├── app.py
├── research_papers.db
├── requirements.txt
└── README.md
```

## 📊 Dataset Information

- Dataset Source: AMiner DBLP
- Original Research Papers: 2,000
- Additional Research Papers: 8,000
- Total Research Papers: 10,000
- Storage: SQLite Database

## 🤖 Machine Learning Approach

1. Combine research paper titles, domains, and abstracts.
2. Clean and preprocess textual data.
3. Convert text into numerical vectors using TF-IDF.
4. Calculate similarity using cosine distance.
5. Identify and recommend the most similar research papers.

## ▶️ Run Locally

Clone the repository:

```bash
git clone https://github.com/bhariharan19-harish/ResearchRadar-AI.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 🌐 Live Demo

Explore the deployed application:

https://researchradar-ai-keczxbwchnjr2u52agnrpf.streamlit.app/

## 🎯 Project Outcome

ResearchRadar AI demonstrates practical implementation of machine learning, text analytics, recommendation systems, database management, and interactive data visualization in an academic research discovery application.

---

**Developed as a Data Science Project**

Technologies: Python | Machine Learning | NLP | SQL | Streamlit
