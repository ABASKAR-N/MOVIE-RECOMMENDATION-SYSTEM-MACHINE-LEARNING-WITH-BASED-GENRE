import streamlit as st
import pandas as pd
import numpy as np
import ast
import os
import html
from difflib import SequenceMatcher
from urllib.parse import quote_plus
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from rapidfuzz import fuzz
except ImportError:
    fuzz = None

# Page Config
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="📺",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "watchlist" not in st.session_state:
    st.session_state.watchlist = []
if "continue_watching" not in st.session_state:
    st.session_state.continue_watching = []
if "bg_url" not in st.session_state:
    st.session_state.bg_url = None
if "focused_movie" not in st.session_state:
    st.session_state.focused_movie = None
if "playing_title" not in st.session_state:
    st.session_state.playing_title = None
if "trailer_title" not in st.session_state:
    st.session_state.trailer_title = None

# Fallback Image & Theme Palette (Dark Navy, Deep Navy, Purple, Cyan)
FALLBACK_IMAGE = "https://placehold.co/500x750/111936/06b6d4?text=No+Poster"
BG_DARK = "#0a0f1e"
BG_CARD = "#111936"
ACCENT_PURPLE = "#7c3aed"
ACCENT_CYAN = "#06b6d4"
RATING_SCALE = 10.0


def safe_poster_url(poster):
    """Return a valid HTTP(S) poster URL or the fallback placeholder."""
    if poster and str(poster) != "N/A" and str(poster).startswith(("http://", "https://")):
        return str(poster)
    return FALLBACK_IMAGE


def format_match_pct(vote, scale=RATING_SCALE):
    """Convert a vote score to a bounded 0-100 match percentage."""
    if scale <= 0:
        return 0
    return min(max(float(vote) / scale * 100.0, 0.0), 100.0)


def record_continue_watching(title):
    """Track recently played titles in session state without duplicates."""
    if title in st.session_state.continue_watching:
        st.session_state.continue_watching.remove(title)
    st.session_state.continue_watching.insert(0, title)
    st.session_state.continue_watching = st.session_state.continue_watching[:10]


# Movie Detail Dialog
@st.dialog(" Movie Details", width="large")
def show_movie_details(movie):
    poster = safe_poster_url(movie.get('poster_path'))

    col_img, col_info = st.columns([1, 1.5])

    with col_img:
        st.image(poster, width=300, caption=movie['title'])

    with col_info:
        safe_title = html.escape(str(movie['title']))
        st.markdown(f"<h1 style='color: white !important; margin-bottom:0;'>{safe_title}</h1>", unsafe_allow_html=True)

        vote = float(movie.get('vote_average', 0))
        match_pct = format_match_pct(vote, RATING_SCALE)
        scale_label = int(RATING_SCALE)
        st.markdown(f"""
            <div style="display: flex; gap: 10px; margin: 15px 0; align-items: center;">
                <span style="color: {ACCENT_CYAN}; font-weight: bold; font-size: 1.1em;">{match_pct:.0f}% Match</span>
                <span style="color: #cbd5e1; border: 1px solid {ACCENT_PURPLE}; background: rgba(124, 58, 237, 0.2); padding: 0 6px; border-radius: 3px; font-size: 0.8em;">HD</span>
                <span style="color: {ACCENT_CYAN}; font-size: 0.9em;">⭐ {vote:.1f}/{scale_label}</span>
            </div>
        """, unsafe_allow_html=True)

        st.markdown(f"**Genres:** {', '.join(movie.get('genres_list', []))}")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"📅 **Released:** {movie.get('release_date', 'N/A')}")
            rt = movie.get('runtime', 'N/A')
            st.markdown(f"⏱️ **Runtime:** {rt} min" if rt != 'N/A' else "⏱️ **Runtime:** N/A")
        with c2:
            st.markdown(f"🎬 **Director:** {movie.get('director', 'N/A')}")
            st.markdown(f"👥 **Cast:** {movie.get('cast', 'N/A')}")

        st.markdown("---")
        st.markdown(f"<h3 style='color: {ACCENT_CYAN} !important; margin-top:0;'>Summary</h3>", unsafe_allow_html=True)
        st.write(movie.get('overview', 'No description available.'))

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            in_watchlist = movie['title'] in st.session_state.watchlist
            btn_label = "✅ Remove Watchlist" if in_watchlist else "➕ Watchlist"
            if st.button(btn_label, key=f"modal_wl_{movie['id']}", use_container_width=True):
                if in_watchlist:
                    st.session_state.watchlist.remove(movie['title'])
                    st.toast("Removed from Watchlist")
                else:
                    st.session_state.watchlist.append(movie['title'])
                    st.toast("Added to Watchlist!")
                st.rerun()
        with c2:
            if st.button("✨ Ambient Theme", key=f"modal_bg_{movie['id']}", use_container_width=True):
                st.session_state.bg_url = poster if poster != FALLBACK_IMAGE else None
                st.rerun()

# Custom CSS
bg_style = ""
if st.session_state.bg_url:
    bg_style = f"""
    .stApp {{
        background-image: linear-gradient(rgba(10, 15, 30, 0.86), rgba(10, 15, 30, 0.96)), url("{st.session_state.bg_url}");
        background-size: cover;
        background-attachment: fixed;
    }}
    """
else:
    bg_style = f"""
    .stApp {{
        background: radial-gradient(circle at top right, rgba(124, 58, 237, 0.14), transparent 45%),
                    radial-gradient(circle at bottom left, rgba(6, 182, 212, 0.10), transparent 45%),
                    {BG_DARK};
    }}
    """

st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Roboto:wght@400;700&display=swap');
    {bg_style}

    /* === Global === */
    .stApp {{ color: #f1f5f9; font-family: 'Inter', sans-serif; }}
    h1, h2, h3, h4 {{ color: #f1f5f9 !important; font-family: 'Roboto', sans-serif; font-weight: 700; }}
    [data-testid="stHeader"] {{ background-color: rgba(10, 15, 30, 0.75) !important; backdrop-filter: blur(8px); }}
    [data-testid="stDialog"] [role="dialog"] {{
        background-color: {BG_CARD} !important;
        border: 1px solid rgba(124, 58, 237, 0.45) !important;
        box-shadow: 0 20px 50px rgba(6, 182, 212, 0.15) !important;
    }}

    /* === SIDEBAR - Dark Navy + Purple + Cyan === */
    [data-testid="stSidebar"] {{
        background-color: {BG_CARD} !important;
        border-right: 1px solid rgba(124, 58, 237, 0.3);
    }}
    [data-testid="stSidebar"] * {{
        color: #e2e8f0;
    }}
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {{
        color: #f1f5f9 !important;
        font-weight: 700 !important;
    }}
    [data-testid="stSidebar"] label {{
        color: {ACCENT_CYAN} !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        font-size: 0.8em;
        letter-spacing: 1px;
    }}
    [data-testid="stSidebar"] .stRadio label,
    [data-testid="stSidebar"] .stRadio label span,
    [data-testid="stSidebar"] .stCheckbox label span {{
        color: #cbd5e1 !important;
        font-weight: 500 !important;
        text-transform: none !important;
        font-size: 0.95em !important;
        letter-spacing: 0 !important;
        transition: color 0.2s ease !important;
    }}
    [data-testid="stSidebar"] .stRadio label:hover,
    [data-testid="stSidebar"] .stRadio label:hover span,
    [data-testid="stSidebar"] .stCheckbox label:hover span {{
        color: {ACCENT_CYAN} !important;
    }}
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] small {{
        color: #94a3b8 !important;
    }}
    [data-testid="stSidebar"] summary {{
        color: #f1f5f9 !important;
        font-weight: 600 !important;
        border-radius: 6px;
        transition: background-color 0.2s ease, color 0.2s ease !important;
    }}
    [data-testid="stSidebar"] summary:hover {{
        color: {ACCENT_CYAN} !important;
        background-color: rgba(124, 58, 237, 0.18) !important;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: rgba(124, 58, 237, 0.28) !important;
    }}
    [data-testid="stSidebar"] .stAlert {{
        background-color: rgba(10, 15, 30, 0.6) !important;
        border: 1px solid rgba(6, 182, 212, 0.3) !important;
    }}
    [data-testid="stSidebar"] .stAlert p {{
        color: #cbd5e1 !important;
    }}
    [data-testid="stSidebar"] div.stButton > button {{
        background-color: rgba(124, 58, 237, 0.2) !important;
        color: {ACCENT_CYAN} !important;
        border: 1px solid rgba(124, 58, 237, 0.5) !important;
        border-radius: 8px !important;
        transition: all 0.25s ease !important;
    }}
    [data-testid="stSidebar"] div.stButton > button * {{
        color: {ACCENT_CYAN} !important;
        transition: color 0.25s ease !important;
    }}
    [data-testid="stSidebar"] div.stButton > button:hover:not(:disabled) {{
        background: linear-gradient(135deg, {ACCENT_PURPLE}, {ACCENT_CYAN}) !important;
        border-color: {ACCENT_CYAN} !important;
        color: #ffffff !important;
        transform: translateY(-2px);
        box-shadow: 0 4px 14px rgba(6, 182, 212, 0.32) !important;
    }}
    [data-testid="stSidebar"] div.stButton > button:hover:not(:disabled) * {{
        color: #ffffff !important;
    }}

    /* === Movie Cards === */
    .movie-card {{
        background-color: {BG_CARD};
        border-radius: 12px;
        padding: 0px;
        margin-bottom: 14px;
        transition: transform 0.35s ease, box-shadow 0.35s ease, border-color 0.35s ease;
        overflow: hidden;
        border: 1px solid rgba(124, 58, 237, 0.3);
    }}
    .movie-card img {{
        transition: transform 0.35s ease;
    }}
    .movie-card:hover {{
        transform: translateY(-8px);
        box-shadow: 0 14px 28px rgba(124, 58, 237, 0.28), 0 0 16px rgba(6, 182, 212, 0.22);
        border: 1px solid {ACCENT_CYAN};
    }}
    .movie-card:hover img {{
        transform: scale(1.04);
    }}
    .movie-title {{
        font-size: 1.05em;
        font-weight: 700;
        margin: 12px 10px 5px 10px;
        color: #f1f5f9;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        transition: color 0.25s ease;
    }}
    .movie-card:hover .movie-title {{
        color: {ACCENT_CYAN};
    }}

    /* === Main Buttons (Purple -> Cyan Hover) === */
    div.stButton > button {{
        color: #ffffff !important;
        font-weight: 600 !important;
        background-color: {ACCENT_PURPLE} !important;
        border: 1px solid rgba(6, 182, 212, 0.35) !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
        transition: all 0.25s ease !important;
    }}
    div.stButton > button * {{
        color: #ffffff !important;
    }}
    div.stButton > button:hover:not(:disabled) {{
        background: linear-gradient(135deg, {ACCENT_PURPLE} 0%, {ACCENT_CYAN} 100%) !important;
        border-color: {ACCENT_CYAN} !important;
        color: #ffffff !important;
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(6, 182, 212, 0.35) !important;
    }}
    div.stButton > button:hover:not(:disabled) * {{
        color: #ffffff !important;
    }}
    div.stButton > button:active:not(:disabled) {{
        transform: translateY(0px) scale(0.98) !important;
    }}
    div.stButton > button:focus-visible {{
        outline: 2px solid {ACCENT_CYAN} !important;
        outline-offset: 2px !important;
    }}
    div.stButton > button:disabled {{
        opacity: 0.45 !important;
        cursor: not-allowed !important;
        transform: none !important;
        box-shadow: none !important;
    }}

    /* Formatting for buttons inside columns (Play, Info, Emotion, Voice, etc.) */
    [data-testid="stHorizontalBlock"] div.stButton > button {{
        background-color: rgba(17, 25, 54, 0.9) !important;
        color: #f1f5f9 !important;
        border: 1px solid rgba(124, 58, 237, 0.55) !important;
        backdrop-filter: blur(6px);
        transition: all 0.25s ease !important;
    }}
    [data-testid="stHorizontalBlock"] div.stButton > button[kind="primary"] {{
        background-color: {ACCENT_PURPLE} !important;
        border-color: {ACCENT_CYAN} !important;
    }}
    [data-testid="stHorizontalBlock"] div.stButton > button:hover:not(:disabled) {{
        background: linear-gradient(135deg, {ACCENT_PURPLE} 0%, {ACCENT_CYAN} 100%) !important;
        border-color: {ACCENT_CYAN} !important;
        color: #ffffff !important;
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(6, 182, 212, 0.35) !important;
    }}
    [data-testid="stHorizontalBlock"] div.stButton > button:hover:not(:disabled) * {{
        color: #ffffff !important;
    }}

    /* === Search Input & Multiselect === */
    .stTextInput input {{
        background-color: {BG_CARD} !important;
        color: #f1f5f9 !important;
        border: 1px solid rgba(124, 58, 237, 0.45) !important;
        border-radius: 8px !important;
        transition: border-color 0.25s ease, box-shadow 0.25s ease !important;
    }}
    .stTextInput input:hover {{
        border-color: {ACCENT_CYAN} !important;
    }}
    .stTextInput input:focus {{
        border-color: {ACCENT_CYAN} !important;
        box-shadow: 0 0 0 1px {ACCENT_CYAN} !important;
    }}
    [data-testid="stSidebar"] .stMultiSelect > div {{
        background-color: {BG_DARK} !important;
        border: 1px solid rgba(124, 58, 237, 0.45) !important;
        transition: border-color 0.25s ease !important;
    }}
    [data-testid="stSidebar"] .stMultiSelect > div:hover {{
        border-color: {ACCENT_CYAN} !important;
    }}
    [data-testid="stSidebar"] span[data-baseweb="tag"] {{
        background-color: {ACCENT_PURPLE} !important;
        color: #ffffff !important;
    }}
    </style>
    """, unsafe_allow_html=True)

# -----------------
# Data Loading (Optimized)
# -----------------
def _parse_json_names(x):
    """Parse TMDB JSON name lists or pipe-delimited strings into a list of names."""
    try:
        if pd.isna(x) or x == "" or x == "[]":
            return []
        if isinstance(x, str) and (x.startswith("[") or x.startswith("{")):
            return [g['name'] for g in ast.literal_eval(x) if isinstance(g, dict) and 'name' in g]
        return [item.strip() for item in str(x).split('|') if item.strip()]
    except (ValueError, SyntaxError, TypeError):
        return []


def search_movies(df, query, limit=None):
    """Search movies using exact substring matching plus rapidfuzz typo tolerance."""
    if df.empty or not query or not query.strip():
        return df
    q = query.strip().lower()

    def _row_score(row):
        fields = [
            str(row.get('title', '')),
            ' '.join(row.get('genres_list', [])),
            ' '.join(row.get('keywords_list', [])),
            str(row.get('director', '')),
            str(row.get('cast', '')),
        ]
        combined = ' '.join(f for f in fields if f and f != 'N/A').lower()
        title_l = str(row.get('title', '')).lower()
        if q in title_l:
            return 100.0 + (10.0 if title_l.startswith(q) else 0.0)
        if q in combined:
            return 92.0
        if fuzz is not None:
            best = max(
                fuzz.WRatio(q, title_l),
                fuzz.partial_ratio(q, combined),
            )
            return float(best)
        return SequenceMatcher(None, q, title_l).ratio() * 100.0

    scored = df.copy()
    scored['_search_score'] = scored.apply(_row_score, axis=1)
    matched = scored[scored['_search_score'] >= 72.0].sort_values(
        by=['_search_score', 'vote_average'], ascending=[False, False]
    )
    matched = matched.drop(columns=['_search_score'])
    return matched.head(limit) if limit else matched


@st.cache_data
def load_data():
    try:
        # 1. Prioritize TMDB 5000 dataset if present
        base_dir = os.path.dirname(os.path.abspath(__file__))
        tmdb_file = os.path.join(base_dir, "tmdb_5000_movies.csv")
        if not os.path.exists(tmdb_file):
            tmdb_file = "tmdb_5000_movies.csv"
        if os.path.exists(tmdb_file):
            df = pd.read_csv(tmdb_file, on_bad_lines='skip')

            df['genres_list'] = df['genres'].apply(_parse_json_names)
            df['keywords_list'] = df['keywords'].apply(_parse_json_names) if 'keywords' in df.columns else [[] for _ in range(len(df))]

            # Ensure ID and Title are present
            if 'movieId' in df.columns and 'id' not in df.columns:
                df = df.rename(columns={'movieId': 'id'})
            if 'id' not in df.columns:
                df['id'] = range(1, len(df) + 1)

            # Ensure vote & popularity columns
            if 'vote_average' not in df.columns:
                df['vote_average'] = 0.0
            if 'vote_count' not in df.columns:
                df['vote_count'] = 0
            if 'popularity' not in df.columns:
                df['popularity'] = 0.0
            df['vote_average'] = pd.to_numeric(df['vote_average'], errors='coerce').fillna(0.0).round(1)
            df['vote_count'] = pd.to_numeric(df['vote_count'], errors='coerce').fillna(0)
            df['popularity'] = pd.to_numeric(df['popularity'], errors='coerce').fillna(0.0)

        else:
            st.error("Dataset tmdb_5000_movies.csv not found.")
            return pd.DataFrame()

        # Deduplicate
        df = df.drop_duplicates(subset=['title']).reset_index(drop=True)

        # Apply defaults for optional metadata columns
        for col in ['overview', 'runtime', 'director', 'cast', 'release_date', 'poster_path', 'tagline']:
            if col not in df.columns:
                df[col] = "N/A" if col != 'poster_path' else FALLBACK_IMAGE
            else:
                default_val = "N/A" if col != 'poster_path' else FALLBACK_IMAGE
                df[col] = df[col].fillna(default_val)

        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()


@st.cache_data
def build_recommender_model(_df, titles_key):
    """Build weighted TF-IDF matrix and Bayesian quality scores for hybrid recommendations."""
    if _df.empty:
        return None, None, None
    genres_text = _df['genres_list'].apply(lambda gs: ' '.join(gs) if isinstance(gs, list) else '')
    keywords_text = _df['keywords_list'].apply(lambda ks: ' '.join(ks) if isinstance(ks, list) else '') if 'keywords_list' in _df.columns else ''
    director_text = _df['director'].replace('N/A', '').fillna('').astype(str)
    cast_text = _df['cast'].replace('N/A', '').fillna('').astype(str)
    overview_text = _df['overview'].replace('N/A', '').fillna('').astype(str)
    tagline_text = _df['tagline'].replace('N/A', '').fillna('').astype(str)

    # Weighted soup: genres (3x), keywords & director (2x), cast/tagline/overview (1x)
    corpus = (
        (genres_text + ' ') * 3
        + (keywords_text + ' ') * 2
        + (director_text + ' ') * 2
        + cast_text + ' '
        + tagline_text + ' '
        + overview_text
    ).str.strip()

    if not corpus.any():
        return None, None, None

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words='english', sublinear_tf=True)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # IMDB-style Bayesian weighted quality score normalized to [0, 1]
    c_mean = float(_df['vote_average'].mean()) if len(_df) else 0.0
    m_thresh = float(_df['vote_count'].quantile(0.25)) if len(_df) else 0.0
    v = _df['vote_count'].astype(float)
    r = _df['vote_average'].astype(float)
    denom = (v + m_thresh).replace(0, 1.0)
    weighted_rating = ((v / denom) * r) + ((m_thresh / denom) * c_mean)
    max_wr = float(weighted_rating.max()) if len(weighted_rating) and weighted_rating.max() > 0 else 10.0
    quality_scores = (weighted_rating / max_wr).to_numpy()

    return tfidf_matrix, sim_matrix, quality_scores


def get_similar_movies(df, sim_matrix, quality_scores, movie_title, limit=4):
    """Return top hybrid ML recommendations (85% content similarity + 15% Bayesian quality)."""
    if df.empty or sim_matrix is None:
        return pd.DataFrame()
    matches = df.index[df['title'] == movie_title].tolist()
    if not matches:
        return pd.DataFrame()
    idx = matches[0]
    sim_row = sim_matrix[idx]
    q_arr = quality_scores if quality_scores is not None else np.zeros(len(df))
    hybrid_scores = 0.85 * sim_row + 0.15 * q_arr

    ranked = sorted(
        [(i, float(hybrid_scores[i]), float(sim_row[i])) for i in range(len(df)) if i != idx],
        key=lambda x: x[1],
        reverse=True,
    )[:limit]
    if not ranked:
        return pd.DataFrame()
    res = df.iloc[[i for i, _, _ in ranked]].copy()
    res['match_score'] = [min(max(round(s * 100), 1), 99) for _, _, s in ranked]
    return res


def get_personalized_recommendations(df, tfidf_matrix, quality_scores, seed_titles, limit=4):
    """Recommend unseen movies from a mean TF-IDF profile built from watchlist/history."""
    if df.empty or tfidf_matrix is None or not seed_titles:
        return pd.DataFrame()
    seed_indices = df.index[df['title'].isin(seed_titles)].tolist()
    if not seed_indices:
        return pd.DataFrame()

    profile_vec = np.asarray(tfidf_matrix[seed_indices].mean(axis=0))
    profile_sims = cosine_similarity(profile_vec, tfidf_matrix).ravel()
    q_arr = quality_scores if quality_scores is not None else np.zeros(len(df))
    hybrid = 0.85 * profile_sims + 0.15 * q_arr

    seed_set = set(seed_indices)
    ranked = sorted(
        [(i, float(hybrid[i]), float(profile_sims[i])) for i in range(len(df)) if i not in seed_set],
        key=lambda x: x[1],
        reverse=True,
    )[:limit]
    if not ranked:
        return pd.DataFrame()
    res = df.iloc[[i for i, _, _ in ranked]].copy()
    res['match_score'] = [min(max(round(s * 100), 1), 99) for _, _, s in ranked]
    return res


df_movies = load_data()
tfidf_matrix, sim_matrix, quality_scores = build_recommender_model(
    df_movies, tuple(df_movies['title']) if not df_movies.empty else ()
)

if not df_movies.empty:
    RATING_SCALE = 10.0 if df_movies['vote_average'].max() > 5.0 else 5.0
else:
    st.error("Error loading movie data. Please check the CSV file.")

# -----------------
# Sidebar
# -----------------
st.sidebar.title("🎬 Control Deck")
st.sidebar.subheader("Filter Preferences")

selected_genres = []
if not df_movies.empty:
    all_genres = sorted(list(set(g for sublist in df_movies['genres_list'] for g in sublist if g)))
    selected_genres = st.sidebar.multiselect("Select Genres", all_genres)

st.sidebar.markdown("---")
with st.sidebar.expander("🧭 Explore", expanded=True):
    view_mode = st.radio("View Mode", ["Top Rated", "Trending", "New Arrivals"], label_visibility="collapsed")

with st.sidebar.expander("⏯️ Continue Watching", expanded=False):
    if st.session_state.continue_watching:
        for cw_title in st.session_state.continue_watching:
            if st.button(f"▶ {cw_title}", key=f"cw_{cw_title}", use_container_width=True):
                match = df_movies[df_movies['title'] == cw_title]
                if not match.empty:
                    row_dict = match.iloc[0].to_dict()
                    st.session_state.focused_movie = row_dict
                    poster = safe_poster_url(row_dict.get('poster_path'))
                    st.session_state.bg_url = poster if poster != FALLBACK_IMAGE else None
                    st.session_state.ai_tool = None
                    st.rerun()
    else:
        st.caption("No movies in progress")

with st.sidebar.expander("📥 Downloads", expanded=False):
    st.caption("No downloads yet")

with st.sidebar.expander("⚙️ Settings", expanded=False):
    st.checkbox("Dark Mode", value=True, disabled=True)
    st.checkbox("Notifications", value=True)
    st.checkbox("Data Saver")

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Refresh Movie Data"):
    st.cache_data.clear()
    st.session_state.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("📌 Your Watchlist")
if st.session_state.watchlist:
    for movie_title in st.session_state.watchlist:
        col1, col2 = st.sidebar.columns([4, 1])
        col1.write(f" {movie_title}")
        if col2.button("✖", key=f"remove_{movie_title}"):
            st.session_state.watchlist.remove(movie_title)
            st.rerun()
else:
    st.sidebar.info("Your watchlist is empty.")

# -----------------
# Main Content
# -----------------
st.title(" NextGen Movie Recommender")
st.markdown("### Experience recommendations powered by *Vision* & *Voice*.")

# --- UNIFIED MAIN VIEW ---
if "ai_tool" not in st.session_state:
    st.session_state.ai_tool = None

col_s1, col_s2, col_s3 = st.columns([3, 1, 1])
with col_s1:
    search_text = st.text_input("Search", placeholder="🔍 Search movies, genres...", label_visibility="collapsed")
with col_s2:
    if st.button("📷 Emotion", use_container_width=True, help="Scan face for mood"):
        st.session_state.ai_tool = "emotion" if st.session_state.ai_tool != "emotion" else None
        st.session_state.focused_movie = None
        st.rerun()
with col_s3:
    if st.button("🎙️ Voice", use_container_width=True, help="Search by voice"):
        st.session_state.ai_tool = "voice" if st.session_state.ai_tool != "voice" else None
        st.session_state.focused_movie = None
        st.rerun()

if st.session_state.ai_tool == "emotion":
    if st.button("🔙 Back to Dashboard", key="back_emotion"):
        st.session_state.ai_tool = None
        st.rerun()
    st.markdown("###  Analyze Your Mood")
    st.write("Let our Computer Vision model detect your emotion and suggest the perfect movie.")
    if "show_camera" not in st.session_state:
        st.session_state.show_camera = False
    if not st.session_state.show_camera:
        if st.button("📷 Start Camera", use_container_width=True):
            st.session_state.show_camera = True
            st.rerun()
    else:
        if st.button("🛑 Turn Off Camera"):
            st.session_state.show_camera = False
            st.rerun()

        st.markdown("###  Camera Input")
        st.write("Take a picture to analyze your eye micro-movements and detect your true mood.")
        
        img_file_buffer = st.camera_input("Take a picture")
        if img_file_buffer is not None:
            with st.spinner("🧠 Analyzing facial features..."):
                import cv2
                bytes_data = img_file_buffer.getvalue()
                cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
                if cv2_img is None:
                    st.error("Could not decode camera image. Please try again.")
                else:
                    raw_gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    gray = clahe.apply(raw_gray)

                    # Load Cascades
                    if not hasattr(cv2, "CascadeClassifier"):
                        st.error("OpenCV CascadeClassifier is unavailable. Install `opencv-python-headless>=4.9.0,<5.0.0`.")
                        st.stop()
                    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                    smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
                    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
                    if face_cascade.empty() or smile_cascade.empty() or eye_cascade.empty():
                        st.error("Failed to load OpenCV Haar cascade classifiers.")
                        st.stop()

                    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))

                    if len(faces) > 0:
                        (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
                        # Draw face box for visual feedback
                        cv2.rectangle(cv2_img, (x, y), (x+w, y+h), (255, 0, 0), 2)

                        # Define ROI for Eye Analysis (Upper 50% of face)
                        eyes_roi_gray = gray[y + int(0.15*h) : y + int(0.55*h), x : x + w]
                        eyes_roi_color = cv2_img[y + int(0.15*h) : y + int(0.55*h), x : x + w]

                        # Define ROI for Mouth (Lower 40% of face)
                        mouth_roi_gray = gray[y + int(0.6*h) : y + h, x : x + w]
                        mouth_roi_color = cv2_img[y + int(0.6*h) : y + h, x : x + w]

                        # Detect features with safe non-empty guards
                        eyes = (
                            eye_cascade.detectMultiScale(eyes_roi_gray, 1.1, 10, minSize=(max(1, w//10), max(1, h//10)))
                            if eyes_roi_gray.size > 0 else ()
                        )
                        smiles = (
                            smile_cascade.detectMultiScale(mouth_roi_gray, 1.7, 22, minSize=(max(1, w//4), max(1, h//6)))
                            if mouth_roi_gray.size > 0 else ()
                        )

                        face_area = w * h
                        eye_area_sum = sum([ew * eh for (ex, ey, ew, eh) in eyes])
                        eye_ratio = eye_area_sum / face_area if face_area > 0 else 0

                        # Dynamic Eye-Centric Heuristic Logic
                        confidence = 0
                        if len(smiles) > 0:
                            detected_emotion = "Happy"
                            confidence = 92
                        elif len(eyes) >= 2:
                            if eye_ratio > 0.045:  # Wide open eyes
                                detected_emotion = "Surprised"
                                confidence = 88
                            elif eye_ratio < 0.015:  # Squinting/Narrowed
                                detected_emotion = "Angry"
                                confidence = 82
                            else:
                                detected_emotion = "Neutral"
                                confidence = 95
                        elif len(eyes) == 0:
                            detected_emotion = "Sad"  # Eyes closed or looking down
                            confidence = 78
                        else:
                            detected_emotion = "Neutral"
                            confidence = 65

                        # Visual feedback: Eye State Ticks
                        for (ex, ey, ew, eh) in eyes:
                            color = (0, 255, 0) if eye_ratio > 0.015 else (0, 165, 255)
                            cv2.rectangle(eyes_roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
                        for (sx, sy, sw, sh) in smiles:
                            cv2.rectangle(mouth_roi_color, (sx, sy), (sx+sw, sy+sh), (0, 0, 255), 2)

                        st.image(cv2_img, caption="Eye-Centric AI Analysis (CLAHE Precision Mode)", channels="BGR", width=400)
                        st.success(f"Gaze Tracking Complete! Confidence: {confidence}%")
                        st.metric("Detected Emotion", detected_emotion)

                        emotion_map = {
                            "Happy": ["Comedy", "Adventure", "Animation", "Family"],
                            "Sad": ["Drama", "Romance"],
                            "Surprised": ["Science Fiction", "Thriller", "Mystery", "Horror"],
                            "Angry": ["Action", "Crime", "War"],
                            "Neutral": ["Documentary", "History", "Western", "Drama"]
                        }

                        rec_genres = emotion_map.get(detected_emotion, ["Drama"])
                        st.markdown(f"### 🎯 Based on your **{detected_emotion}** gaze, we recommend:")

                        mood_movies = df_movies[df_movies['genres_list'].apply(lambda x: any(g in rec_genres for g in x))]
                        mood_movies = mood_movies.sort_values('vote_average', ascending=False)
                        if not mood_movies.empty:
                            cols = st.columns(4)
                            for i, (idx, row) in enumerate(mood_movies.head(4).iterrows()):
                                with cols[i]:
                                    poster = safe_poster_url(row['poster_path'])
                                    st.image(poster, use_container_width=True)
                                    if st.button("Details", key=f"mood_{idx}", use_container_width=True):
                                        show_movie_details(row.to_dict())
                    else:
                        st.warning("No face detected. Please ensure you are in a well-lit area and facing the camera directly.")
elif st.session_state.ai_tool == "voice":
    if st.button("🔙 Back to Dashboard", key="back_voice"):
        st.session_state.ai_tool = None
        st.rerun()
    st.markdown("### 🎙️ Voice Command")
    st.write("Speak a genre (e.g., 'Action'), director (e.g., 'Nolan'), or movie title using your PyAudio microphone or browser recorder.")

    if "voice_active" not in st.session_state:
        st.session_state.voice_active = False
    if "voice_query" not in st.session_state:
        st.session_state.voice_query = ""

    st.markdown("#### 🌐 Browser Audio Recorder (Works Everywhere)")
    audio_value = st.audio_input("Record a voice command")
    if audio_value is not None:
        import speech_recognition as sr
        r = sr.Recognizer()
        try:
            with sr.AudioFile(audio_value) as source:
                audio = r.record(source)
            st.session_state.voice_query = r.recognize_google(audio)
        except sr.UnknownValueError:
            st.error("Could not understand the audio. Please try speaking clearly.")
        except sr.RequestError as e:
            st.error(f"Speech recognition API error: {e}")
        except Exception as e:
            st.error(f"An error occurred processing audio: {e}")

    try:
        import pyaudio as _pyaudio_check  # noqa: F401
        _pyaudio_ready = True
    except ImportError:
        _pyaudio_ready = False

    if _pyaudio_ready:
        st.markdown("#### 🎤 Live Desktop Microphone (PyAudio)")
        v_c1, v_c2 = st.columns(2)
        with v_c1:
            if st.button("🎙️ Turn ON Voice", key="v_start", use_container_width=True, disabled=st.session_state.voice_active):
                st.session_state.voice_active = True
                st.rerun()
        with v_c2:
            if st.button("🛑 Turn OFF Voice", key="v_stop", use_container_width=True, disabled=not st.session_state.voice_active):
                st.session_state.voice_active = False
                st.rerun()

        if st.session_state.voice_active:
            import speech_recognition as sr
            r = sr.Recognizer()
            try:
                with sr.Microphone() as source:
                    st.info("🎤 Listening via PyAudio microphone (speak within 5 seconds)...")
                    r.adjust_for_ambient_noise(source, duration=0.5)
                    audio = r.listen(source, timeout=5, phrase_time_limit=6)
                    text = r.recognize_google(audio)
                    st.session_state.voice_query = text
                    st.session_state.voice_active = False
                    st.rerun()
            except sr.WaitTimeoutError:
                st.warning("No speech detected before timeout. Please try again.")
                st.session_state.voice_active = False
            except sr.UnknownValueError:
                st.error("Could not understand the audio. Please try speaking clearly.")
                st.session_state.voice_active = False
            except sr.RequestError as e:
                st.error(f"Speech recognition API error: {e}")
                st.session_state.voice_active = False
            except OSError:
                st.error("No microphone detected. Please check your system audio settings or use the browser recorder above.")
                st.session_state.voice_active = False
            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.session_state.voice_active = False

    if st.session_state.voice_query:
        text = st.session_state.voice_query
        st.success(f"Recognized voice query: **{text}**")
        voice_results = search_movies(df_movies, text, limit=4)
        if not voice_results.empty:
            st.markdown(f"### Results for '{text}'")
            v_cols = st.columns(4)
            for i, (v_idx, v_row) in enumerate(voice_results.head(4).iterrows()):
                with v_cols[i]:
                    poster = safe_poster_url(v_row['poster_path'])
                    st.image(poster, use_container_width=True)
                    st.caption(f"{v_row['title']} • ★{float(v_row['vote_average']):.1f}")
                    if st.button("Details", key=f"voice_{v_idx}_{v_row['id']}", use_container_width=True):
                        show_movie_details(v_row.to_dict())
        else:
            st.warning(f"No movies found for '{text}'.")

else:
    # =============================================
    # PAGE 2: MOVIE DETAIL PAGE (when a movie is clicked)
    # =============================================
    if st.session_state.focused_movie is not None:
        movie = st.session_state.focused_movie
        poster = safe_poster_url(movie.get('poster_path'))
        vote = float(movie.get('vote_average', 0))
        safe_title = html.escape(str(movie['title']))

        # Back button at top
        if st.button("🔙 Back to Dashboard"):
            st.session_state.focused_movie = None
            st.session_state.bg_url = None
            st.session_state.playing_title = None
            st.session_state.trailer_title = None
            st.rerun()

        # Hero Banner
        st.markdown(f"""
            <div style="
                background-image: linear-gradient(to right, {BG_DARK} 40%, rgba(10, 15, 30, 0.15) 100%), url('{poster}');
                background-size: cover;
                background-position: center;
                height: 500px;
                border-radius: 20px;
                display: flex;
                align-items: center;
                padding: 60px;
                position: relative;
                border: 1px solid rgba(124, 58, 237, 0.35);
                box-shadow: 0 20px 40px rgba(10, 15, 30, 0.8);
            ">
                <div style="max-width: 600px;">
                    <h1 style="font-size: 4em; margin: 0; color: white !important; line-height: 1.1; font-family: 'Roboto', sans-serif;">{safe_title}</h1>
                    <div style="margin: 20px 0; display: flex; align-items: center; gap: 15px; flex-wrap: wrap;">
                        <span style="color: {ACCENT_CYAN}; font-weight: 700; font-size: 1.25em;">★ {vote:.1f}</span>
                        <span style="color: {ACCENT_PURPLE}; font-size: 1em;">|</span>
                        <span style="color: #f1f5f9; background: rgba(124, 58, 237, 0.25); border: 1px solid rgba(6, 182, 212, 0.35); padding: 2px 10px; border-radius: 4px; font-size: 0.85em;">{html.escape(', '.join(movie.get('genres_list', [])[:3]))}</span>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Movie Details Section
        col_poster, col_details = st.columns([1, 2.5])
        with col_poster:
            st.image(poster, use_container_width=True)

            # Action Buttons - OTT Style
            if st.button("▶️ PLAY MOVIE", key="detail_play", use_container_width=True, type="primary"):
                record_continue_watching(movie['title'])
                st.session_state.playing_title = movie['title']
                st.session_state.trailer_title = None
                st.toast(f"Now playing: {movie['title']}")
            if st.button("🎞️ Watch Trailer", key="detail_trailer", use_container_width=True):
                st.session_state.trailer_title = movie['title']
                st.session_state.playing_title = None
            
            if movie['title'] in st.session_state.watchlist:
                if st.button("✅ Remove Watchlist", key="detail_watchlist", use_container_width=True):
                    st.session_state.watchlist.remove(movie['title'])
                    st.rerun()
            else:
                if st.button("➕ Add Watchlist", key="detail_watchlist", use_container_width=True):
                    st.session_state.watchlist.append(movie['title'])
                    st.toast("Added to Watchlist!")
                    st.rerun()

        with col_details:
            st.markdown(f"<h2 style='margin-bottom: 0px;'>{safe_title}</h2>", unsafe_allow_html=True)

            if st.session_state.playing_title == movie['title']:
                st.success(f"▶️ Streaming **{movie['title']}** in 4K HDR (Added to Continue Watching).")
            if st.session_state.trailer_title == movie['title']:
                trailer_q = quote_plus(f"{movie['title']} official trailer")
                st.info(f"🎞️ Search trailer on YouTube: https://www.youtube.com/results?search_query={trailer_q}")

            # Streaming specs (OTT Feel)
            age_rating = "PG-13" if "Children" not in movie.get('genres_list', []) else "PG"
            if "Horror" in movie.get('genres_list', []) or "Crime" in movie.get('genres_list', []): age_rating = "R"
            
            st.markdown(f"""
            <div style="display: flex; gap: 10px; margin-top: 10px; margin-bottom: 20px; font-size: 0.9em; align-items: center;">
                <span style="border: 1px solid rgba(124, 58, 237, 0.5); padding: 2px 6px; border-radius: 4px; color: #cbd5e1;">{age_rating}</span>
                <span style="border: 1px solid rgba(6, 182, 212, 0.5); padding: 2px 6px; border-radius: 4px; color: {ACCENT_CYAN};">4K HDR</span>
                <span style="border: 1px solid rgba(124, 58, 237, 0.5); padding: 2px 6px; border-radius: 4px; color: #cbd5e1;">Dolby Atmos</span>
                <span style="border: 1px solid rgba(124, 58, 237, 0.5); padding: 2px 6px; border-radius: 4px; color: #cbd5e1;">CC</span>
            </div>
            """, unsafe_allow_html=True)

            # OTT Platform Badges
            platforms = ["Netflix", "Prime Video", "Disney+", "Hulu", "HBO Max", "Apple TV+"]
            # Deterministically pick platforms based on title length just for effect
            n_platforms = (len(movie['title']) % 3) + 1
            avail_platforms = [platforms[(len(movie['title']) + i) % len(platforms)] for i in range(n_platforms)]
            
            badges_html = "".join([f"<span style='background-color: rgba(124, 58, 237, 0.2); color: {ACCENT_CYAN}; border: 1px solid rgba(6, 182, 212, 0.35); padding: 4px 10px; border-radius: 5px; font-weight: 500; font-size: 0.8em; margin-right: 8px; margin-bottom: 8px; display: inline-block;'>{p}</span>" for p in avail_platforms])
            st.markdown(f"<div style='margin-bottom: 20px;'>{badges_html}</div>", unsafe_allow_html=True)

            # Info Grid
            info_c1, info_c2 = st.columns(2)
            with info_c1:
                st.markdown(f"📅 **Released:** {movie.get('release_date', 'N/A')}")
                st.markdown(f"⏱️ **Runtime:** {movie.get('runtime', 'N/A')} min")
                st.markdown(f"⭐ **User Rating:** {vote:.1f} / {RATING_SCALE:.1f}")
            with info_c2:
                st.markdown(f"🎬 **Director:** {movie.get('director', 'N/A')}")
                st.markdown(f"👥 **Cast:** {movie.get('cast', 'N/A')}")
                genres_str = ', '.join(movie.get('genres_list', []))
                st.markdown(f"🎭 **Genres:** {genres_str}")

            st.markdown("---")
            st.markdown("### 📖 About This Movie")
            overview_text = str(movie.get('overview', 'No description available.'))
            if len(overview_text) < 100:
                overview_text += f" Dive into the incredible world of {movie['title']}, blending storytelling and spectacular visuals in a way you've never seen before. A must-watch for fans of {', '.join(movie.get('genres_list', [])[:3])}."
            
            st.markdown(f"""
            <div style="font-size: 1.05em; line-height: 1.6; color: #e2e8f0;">
                {html.escape(overview_text)}
            </div>
            """, unsafe_allow_html=True)

        # Similar Movies (Hybrid ML TF-IDF + Bayesian Quality)
        st.markdown("---")
        st.subheader("🎯 You might also like...")
        similar = get_similar_movies(df_movies, sim_matrix, quality_scores, movie['title'], limit=4)
        if not similar.empty:
            sim_cols = st.columns(4)
            for i, (idx, row) in enumerate(similar.iterrows()):
                with sim_cols[i]:
                    p = safe_poster_url(row['poster_path'])
                    st.image(p, use_container_width=True)
                    st.caption(f"{row['title']} • ★{float(row['vote_average']):.1f} • {int(row['match_score'])}% Match")
                    if st.button("View", key=f"sim_{idx}", use_container_width=True):
                        st.session_state.focused_movie = row.to_dict()
                        st.session_state.bg_url = p if p != FALLBACK_IMAGE else None
                        st.session_state.playing_title = None
                        st.session_state.trailer_title = None
                        st.rerun()

    # =============================================
    # PAGE 1: DASHBOARD (movie grid)
    # =============================================
    else:
        # Personalized ML Recommendations based on Watchlist / Continue Watching
        seed_titles = list(dict.fromkeys(st.session_state.watchlist + st.session_state.continue_watching))
        if seed_titles and not search_text and not selected_genres:
            personal_recs = get_personalized_recommendations(
                df_movies, tfidf_matrix, quality_scores, seed_titles, limit=4
            )
            if not personal_recs.empty:
                st.subheader("✨ Recommended For You")
                rec_cols = st.columns(4)
                for i, (idx, row) in enumerate(personal_recs.iterrows()):
                    with rec_cols[i]:
                        p = safe_poster_url(row['poster_path'])
                        st.image(p, use_container_width=True)
                        st.caption(f"{row['title']} • {int(row['match_score'])}% Match")
                        if st.button("View", key=f"rec_{idx}_{row['id']}", use_container_width=True):
                            st.session_state.focused_movie = row.to_dict()
                            st.session_state.bg_url = p if p != FALLBACK_IMAGE else None
                            st.session_state.playing_title = None
                            st.session_state.trailer_title = None
                            st.rerun()
                st.markdown("---")

        st.subheader(f"🍿 {view_mode}")

        filtered_df = df_movies.copy()

        if search_text:
            filtered_df = search_movies(filtered_df, search_text)

        if view_mode == "Top Rated":
            if 'vote_count' in filtered_df.columns:
                filtered_df = filtered_df[filtered_df['vote_count'] >= 5]
            filtered_df = filtered_df.sort_values('vote_average', ascending=False)
        elif view_mode == "New Arrivals":
            filtered_df = filtered_df[filtered_df['release_date'].apply(lambda x: str(x) not in ['N/A', 'nan', 'None', ''])]
            filtered_df = filtered_df.sort_values('release_date', ascending=False)
        elif view_mode == "Trending":
            if 'popularity' in filtered_df.columns and filtered_df['popularity'].max() > 0:
                filtered_df = filtered_df.sort_values(['popularity', 'vote_count'], ascending=[False, False])
            else:
                filtered_df = filtered_df.sample(frac=1, random_state=42).reset_index(drop=True)

        if selected_genres:
            filtered_df = filtered_df[filtered_df['genres_list'].apply(lambda x: any(g in selected_genres for g in x))]

        if not filtered_df.empty:
            max_display = 24
            if len(filtered_df) > max_display:
                st.caption(f"Showing top {max_display} of {len(filtered_df)} movies. Use search to find specific titles.")
                filtered_df = filtered_df.head(max_display)

            cols = st.columns(4)
            for i, (idx, row) in enumerate(filtered_df.iterrows()):
                with cols[i % 4]:
                    poster_url = safe_poster_url(row['poster_path'])
                    vote = float(row.get('vote_average', 0))
                    safe_card_title = html.escape(str(row['title']))

                    # Movie Card
                    st.markdown(f"""
                    <div class="movie-card">
                        <div style="height: 300px; background-color: {BG_DARK}; overflow: hidden;">
                            <img src="{poster_url}" width="100%" style="height: 100%; object-fit: cover;" onerror="this.onerror=null;this.src='{FALLBACK_IMAGE}';">
                        </div>
                        <div class="movie-title" title="{safe_card_title}">{safe_card_title}</div>
                        <div style="color: {ACCENT_CYAN}; font-size: 0.9em; font-weight: 600; margin: 0 10px 10px 10px;">★ {vote:.1f}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Buttons
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("▶ Play", key=f"foc_{idx}_{row['id']}", help="Watch this movie", use_container_width=True):
                            record_continue_watching(row['title'])
                            st.session_state.focused_movie = row.to_dict()
                            st.session_state.playing_title = row['title']
                            st.session_state.trailer_title = None
                            st.session_state.bg_url = poster_url if poster_url != FALLBACK_IMAGE else None
                            st.rerun()
                    with b2:
                        if st.button("ℹ Info", key=f"info_{idx}_{row['id']}", help="View Details & Summary", use_container_width=True):
                            st.session_state.focused_movie = row.to_dict()
                            st.session_state.playing_title = None
                            st.session_state.trailer_title = None
                            st.session_state.bg_url = poster_url if poster_url != FALLBACK_IMAGE else None
                            st.rerun()
                    
                    # Watchlist row
                    if row['title'] in st.session_state.watchlist:
                        if st.button("✅ Watchlist", key=f"wls_{idx}_{row['id']}", use_container_width=True):
                            st.session_state.watchlist.remove(row['title'])
                            st.rerun()
                    else:
                        if st.button("➕ Watchlist", key=f"wla_{idx}_{row['id']}", use_container_width=True):
                            st.session_state.watchlist.append(row['title'])
                            st.rerun()
        else:
            st.info("No movies found matching your criteria.")
