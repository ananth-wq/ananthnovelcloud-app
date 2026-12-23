import re
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from wordcloud import STOPWORDS, WordCloud

st.set_page_config(page_title="NovelCloud", layout="wide")
st.title("NovelCloud: Book Word Cloud Generator")

st.sidebar.header("Word Cloud Settings")
max_words = st.sidebar.slider("Maximum words", min_value=25, max_value=300, value=100)
colormap = st.sidebar.selectbox(
    "Color palette",
    ["viridis", "plasma", "inferno", "magma", "cividis"],
)
extra_stopwords = st.sidebar.text_input("Exclude extra words (comma-separated)", "")


def extract_pdf_text(uploaded_pdf) -> str:
    reader = PdfReader(uploaded_pdf)
    pages_text = []
    for page in reader.pages:
        page_content = page.extract_text()
        if page_content:
            pages_text.append(page_content)
    return "\n".join(pages_text)


uploaded_file = st.file_uploader(
    "Upload a book or document (.txt or .pdf)",
    type=["txt", "pdf"],
)
pasted_text = st.text_area("Or paste text directly", height=180)

source_text = ""
if uploaded_file is not None:
    if uploaded_file.name.lower().endswith(".pdf"):
        try:
            source_text = extract_pdf_text(uploaded_file)
            if not source_text.strip():
                st.warning(
                    "No extractable text was found in this PDF. "
                    "It may be a scanned/image-based PDF."
                )
        except Exception as exc:
            st.error(f"Could not read PDF: {exc}")
    else:
        source_text = uploaded_file.read().decode("utf-8", errors="ignore")
elif pasted_text.strip():
    source_text = pasted_text

if source_text.strip():
    stopwords = set(STOPWORDS)
    if extra_stopwords.strip():
        stopwords.update(
            word.strip().lower() for word in extra_stopwords.split(",") if word.strip()
        )

    wordcloud = WordCloud(
        width=1000,
        height=500,
        background_color="white",
        max_words=max_words,
        stopwords=stopwords,
        colormap=colormap,
    ).generate(source_text)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

    words = [
        token
        for token in re.findall(r"\b[a-z]{3,}\b", source_text.lower())
        if token not in stopwords
    ]
    top_counts = pd.DataFrame(
        Counter(words).most_common(15),
        columns=["Word", "Count"],
    )
    st.subheader("Top 15 Words")
    st.dataframe(top_counts, use_container_width=True)
else:
    st.info("Upload a .txt or .pdf file, or paste text above to generate a word cloud.")
