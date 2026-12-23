import io
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from pypdf import PdfReader
from wordcloud import STOPWORDS, WordCloud

st.set_page_config(page_title="NovelCloud", layout="wide")
st.title("NovelCloud: Book Word Cloud Generator")

REPO_ROOT = Path(__file__).resolve().parent
SUPPORTED_EXTENSIONS = {".pdf"}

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


@st.cache_data(show_spinner="Reading local PDF...", ttl=86400)
def extract_local_pdf_cached(file_path_str: str, mtime_ns: int) -> str:
    _ = mtime_ns
    return extract_pdf_text_from_stream(file_path_str)


def list_repo_folders(root: Path) -> list[str]:
    folders = ["."]
    for p in sorted(root.rglob("*")):
        if p.is_dir() and not any(part.startswith(".") for part in p.parts):
            rel = p.relative_to(root).as_posix()
            folders.append(rel)
    return folders


def resolve_safe_folder(root: Path, folder_rel: str) -> Path | None:
    target = (root / folder_rel).resolve()
    if target == root or target.is_relative_to(root):
        return target
    return None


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
    ["Repository Folder", "Upload / Paste"],
)

uploaded_file = None
pasted_text = ""
selected_repo_file: Path | None = None
selected_online_url: str | None = None

if input_mode == "Repository Folder":
    folders = list_repo_folders(REPO_ROOT)
    default_idx = folders.index("texts") if "texts" in folders else 0
    selected_folder = st.sidebar.selectbox(
        "Repo folder",
        folders,
        index=default_idx,
    )
    folder_path = resolve_safe
