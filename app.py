import io
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from pypdf import PdfReader
from wordcloud import STOPWORDS, WordCloud

st.set_page_config(page_title="NovelCloud", layout="wide")
st.title("NovelCloud: Book Word Cloud Generator")

ONLINE_BOOKS: dict[str, str] = {
    "IGNCA ASI 84987 (Online PDF)": "https://ignca.gov.in/Asi_data/84987.pdf",
}

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*",
}


def extract_pdf_text_from_stream(pdf_stream) -> str:
    reader = PdfReader(pdf_stream)
    pages_text = []
    for page in reader.pages:
        page_content = page.extract_text()
        if page_content:
            pages_text.append(page_content)
    return "\n".join(pages_text)


@st.cache_data(show_spinner="Downloading and reading online PDF...", ttl=86400)
def fetch_and_extract_pdf_url(url: str) -> str:
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=30)
    response.raise_for_status()
    return extract_pdf_text_from_stream(io.BytesIO(response.content))


def build_shape_mask(shape: str, width: int, height: int) -> np.ndarray | None:
    """Return a WordCloud mask (255 = excluded/background, 0 = drawable)."""
    if shape == "rectangle":
        return None

    y, x = np.ogrid[:height, :width]
    cy, cx = height / 2.0, width / 2.0

    if shape == "circle":
        radius = min(cx, cy) * 0.96
        inside = (x - cx) ** 2 + (y - cy) ** 2 <= radius**2
    elif shape == "ellipse":
        rx, ry = cx * 0.96, cy * 0.96
        inside = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0
    elif shape == "diamond":
        rx, ry = cx * 0.96, cy * 0.96
        inside = (np.abs(x - cx) / rx) + (np.abs(y - cy) / ry) <= 1.0
    else:
        return None

    mask = np.full((height, width), 255, dtype=np.uint8)
    mask[inside] = 0
    return mask


# --- Sidebar: Input & Controls ---
st.sidebar.header("Source Input")
input_mode = st.sidebar.radio(
    "Input source",
    ["Online Books", "Upload / Paste"],
)

uploaded_file = None
pasted_text = ""
selected_online_url: str | None = None

if input_mode == "Online Books":
    choice = st.sidebar.selectbox(
        "Choose a book",
        list(ONLINE_BOOKS.keys()),
    )
    selected_online_url = ONLINE_BOOKS[choice]
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload a book or document (.txt or .pdf)",
        type=["txt", "pdf"],
    )
    pasted_text = st.sidebar.text_area("Or paste text directly", height=160)

st.sidebar.header("Word Cloud Settings")
shape = st.sidebar.selectbox(
    "Canvas / mask shape",
    ["rectangle", "ellipse", "circle", "diamond"],
)
canvas_size = st.sidebar.selectbox(
    "Canvas size (W x H)",
    [
        "1000x500 (Wide)",
        "800x800 (Square)",
        "1200x600 (Banner)",
        "1400x700 (Large)",
    ],
)
background_color = st.sidebar.color_picker("Background color", value="#FFFFFF")
max_words = st.sidebar.slider("Maximum words", min_value=25, max_value=300, value=100)
colormap = st.sidebar.selectbox(
    "Color palette",
    ["viridis", "plasma", "inferno", "magma", "cividis"],
)

st.sidebar.header("Word Filters")
extra_stopwords = st.sidebar.text_input(
    "Exclude words (comma-separated)",
    placeholder="e.g. chapter, said, one",
)
exclude_regex = st.sidebar.text_input(
    "Exclude words matching regex (optional)",
    placeholder="e.g. ^mr|^mrs|\\d+",
)
min_word_length = st.sidebar.slider(
    "Minimum word length",
    min_value=2,
    max_value=10,
    value=3,
)

# Parse canvas dimensions
size_part = canvas_size.split(" ")[0]
width, height = (int(dim) for dim in size_part.split("x"))

# Resolve source text
source_text = ""
if input_mode == "Online Books" and selected_online_url is not None:
    try:
        source_text = fetch_and_extract_pdf_url(selected_online_url)
        if not source_text.strip():
            st.warning(
                "Downloaded the PDF, but no extractable text was found. "
                "It may be a scanned/image-based PDF."
            )
    except requests.RequestException as exc:
        st.error(f"Failed to download online PDF: {exc}")
    except Exception as exc:
        st.error(f"Could not parse online PDF: {exc}")
elif uploaded_file is not None:
    if uploaded_file.name.lower().endswith(".pdf"):
        try:
            source_text = extract_pdf_text_from_stream(uploaded_file)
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

    pattern = rf"\b[a-z]{{{min_word_length},}}\b"
    raw_tokens = re.findall(pattern, source_text.lower())

    compiled_exclude = None
    if exclude_regex.strip():
        try:
            compiled_exclude = re.compile(exclude_regex.strip(), flags=re.IGNORECASE)
        except re.error as exc:
            st.sidebar.error(f"Invalid regex filter: {exc}")

    filtered_words = [
        token
        for token in raw_tokens
        if token not in stopwords
        and (compiled_exclude is None or not compiled_exclude.search(token))
    ]

    if not filtered_words:
        st.warning("All words were filtered out. Relax your stopwords or regex filter.")
    else:
        freq_map = dict(Counter(filtered_words))
        mask = build_shape_mask(shape, width, height)

        wordcloud = WordCloud(
            width=width,
            height=height,
            mask=mask,
            background_color=background_color,
            max_words=max_words,
            stopwords=stopwords,
            colormap=colormap,
            collocations=False,
        ).generate_from_frequencies(freq_map)

        fig_w = max(6.0, width / 120.0)
        fig_h = max(4.0, height / 120.0)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        fig.patch.set_facecolor(background_color)
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig, use_container_width=True)

        top_counts = pd.DataFrame(
            Counter(filtered_words).most_common(15),
            columns=["Word", "Count"],
        )
        st.subheader("Top 15 Words (After Filters)")
        st.dataframe(top_counts, use_container_width=True)
else:
    st.info(
        "Choose an online book or upload/paste text in the sidebar to generate "
        "a word cloud."
    )
