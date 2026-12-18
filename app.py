
import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

st.set_page_config(
    page_title="ResearchRadar AI",
    page_icon="📚",
    layout="wide"
)

import os
DB_PATH = os.path.join(os.path.dirname(__file__), "research_papers.db")


@st.cache_data
def load_data():
    with sqlite3.connect(DB_PATH) as conn:
        data = pd.read_sql_query(
            "SELECT * FROM research_papers",
            conn
        )
    return data


@st.cache_resource
def build_recommendation_model(data):
    text_data = (
        data["title"].fillna("") + " " +
        data["domain"].fillna("") + " " +
        data["abstract"].fillna("")
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2)
    )

    matrix = vectorizer.fit_transform(text_data)

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=6
    )

    model.fit(matrix)

    return vectorizer, matrix, model


df = load_data()

st.title("📚 ResearchRadar AI")
st.subheader("AI-Powered Research Paper Recommendation System")

st.write(
    "Discover research papers, explore academic topics "
    "and analyze citation networks using AI."
)

page = st.sidebar.selectbox(
    "Navigate",
    [
        "Research Overview",
        "Paper Explorer",
        "Paper Recommendations",
        "Citation Analysis"
    ]
)

if page == "Research Overview":

    st.header("Research Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Papers", len(df))
    c2.metric("Research Domains", df["domain"].nunique())
    c3.metric(
        "Average Citations",
        round(df["citation_count"].mean(), 2)
    )
    c4.metric(
        "Network Citations",
        int(df["network_citations"].sum())
    )

    st.subheader("Research Papers")

    st.dataframe(
        df[[
            "title",
            "publication_year",
            "domain",
            "citation_count"
        ]].head(10),
        use_container_width=True
    )

    year_data = (
        df.dropna(subset=["publication_year"])
        .groupby("publication_year")
        .size()
        .reset_index(name="total_papers")
    )

    fig = px.line(
        year_data,
        x="publication_year",
        y="total_papers",
        title="Research Publications by Year"
    )

    st.plotly_chart(fig, use_container_width=True)


elif page == "Paper Explorer":

    st.header("🔍 Research Paper Explorer")

    search_text = st.text_input("Search paper title")

    years = sorted(
        df["publication_year"].dropna().unique().tolist(),
        reverse=True
    )

    selected_year = st.selectbox(
        "Publication Year",
        ["All Years"] + years
    )

    filtered = df.copy()

    if search_text:
        filtered = filtered[
            filtered["title"].str.contains(
                search_text,
                case=False,
                na=False
            )
        ]

    if selected_year != "All Years":
        filtered = filtered[
            filtered["publication_year"] == selected_year
        ]

    st.write("Matching papers:", len(filtered))

    st.dataframe(
        filtered[[
            "title",
            "publication_year",
            "domain",
            "citation_count"
        ]],
        use_container_width=True
    )


elif page == "Paper Recommendations":

    st.header("🤖 AI Paper Recommendations")

    vectorizer, matrix, model = build_recommendation_model(df)

    selected_paper = st.selectbox(
        "Choose a research paper",
        df["title"].fillna("").tolist()
    )

    if st.button("Find Similar Papers"):

        paper_index = df[
            df["title"] == selected_paper
        ].index[0]

        distances, indices = model.kneighbors(
            matrix[paper_index],
            n_neighbors=6
        )

        results = []

        for index, distance in zip(
            indices[0], distances[0]
        ):

            if index == paper_index:
                continue

            results.append({
                "Title": df.iloc[index]["title"],
                "Year": df.iloc[index]["publication_year"],
                "Domain": df.iloc[index]["domain"],
                "Similarity Score": round(
                    1 - float(distance), 4
                )
            })

        st.subheader("Recommended Papers")

        st.dataframe(
            pd.DataFrame(results),
            use_container_width=True
        )


elif page == "Citation Analysis":

    st.header("📊 Citation Analysis")

    top_papers = df.sort_values(
        "network_citations",
        ascending=False
    ).head(10)

    st.subheader("Top 10 Network-Cited Papers")

    fig = px.bar(
        top_papers,
        x="network_citations",
        y="title",
        orientation="h",
        title="Top 10 Papers by Network Citations"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Citation Count Distribution")

    fig2 = px.histogram(
        df,
        x="citation_count",
        nbins=40,
        title="Distribution of Paper Citations"
    )

    st.plotly_chart(fig2, use_container_width=True)


st.sidebar.success("ResearchRadar AI")
st.sidebar.caption("Academic Research Analytics")
