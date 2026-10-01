import ast
import html
import random
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

try:
    import speech_recognition as sr
except Exception:
    sr = None


# ============================================================
# CineMind AI Movie Recommender
# Enhanced OTT-Style Streamlit UI
# ============================================================

st.set_page_config(
    page_title="CineMind | AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CONFIGURATION
# ============================================================

APP_DIR = Path(__file__).resolve().parent
DATA_FILE = APP_DIR / "tmdb_5000_movies.csv"

FALLBACK_IMAGE = (
    "https://placehold.co/500x750/111827/94a3b8"
    "?text=No+Poster"
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "watchlist": [],
    "bg_url": None,
    "focused_movie": None,
    "active_page": "Home",
    "selected_genre": "All",
    "voice_query": "",
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_text(value, fallback=""):
    """
    Safely convert a value to text.
    """
    if value is None or pd.isna(value):
        return fallback

    return str(value).strip()


def parse_list(value):
    """
    Safely parse a Python/JSON-style list stored inside CSV.
    """

    if value is None:
        return []

    if isinstance(value, float) and pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    text = str(value).strip()

    if not text or text in {"[]", "nan", "None"}:
        return []

    try:
        data = ast.literal_eval(text)

        if isinstance(data, list):
            return data

    except Exception:
        pass

    return [text]


def extract_names(value):
    """
    Extract 'name' values from TMDB-style dictionaries.

    Example:

    [{"id": 28, "name": "Action"}]

    becomes:

    ["Action"]
    """

    items = parse_list(value)

    names = []

    for item in items:

        if isinstance(item, dict):

            name = item.get("name")

            if name:
                names.append(str(name))

        elif item:

            names.append(str(item))

    return names


def poster_url(value):
    """
    Convert poster path into a complete image URL.
    """

    value = safe_text(value)

    if not value or value in {"N/A", "nan", "None"}:
        return FALLBACK_IMAGE

    if value.startswith("http://"):
        return value

    if value.startswith("https://"):
        return value

    if value.startswith("/"):
        return "https://image.tmdb.org/t/p/w500" + value

    return FALLBACK_IMAGE


def clean_title(title):
    """
    Clean movie title.
    """

    title = safe_text(
        title,
        "Untitled Movie"
    )

    return re.sub(
        r"\s+",
        " ",
        title
    ).strip()


def year_from_date(value):
    """
    Extract year from release date.
    """

    date = pd.to_datetime(
        value,
        errors="coerce"
    )

    if pd.isna(date):
        return "—"

    return str(date.year)


def movie_match_score(row):
    """
    Calculate a more reliable movie score.

    Instead of directly sorting only by vote_average,
    this combines:

    - rating
    - vote count
    - popularity
    """

    rating = float(
        row.get(
            "vote_average",
            0
        )
        or 0
    )

    votes = float(
        row.get(
            "vote_count",
            0
        )
        or 0
    )

    popularity = float(
        row.get(
            "popularity",
            0
        )
        or 0
    )

    global_mean = 6.5

    prior_votes = 100

    weighted_rating = (
        (
            votes
            / (votes + prior_votes)
        )
        * rating
    ) + (
        (
            prior_votes
            / (votes + prior_votes)
        )
        * global_mean
    )

    popularity_bonus = min(
        popularity / 100.0,
        2.0
    )

    return weighted_rating + popularity_bonus


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_movies(path):

    df = pd.read_csv(path)

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    if "title" not in df.columns:

        if "original_title" in df.columns:

            df["title"] = df[
                "original_title"
            ]

        else:

            df["title"] = (
                "Untitled Movie"
            )

    # --------------------------------------------------------
    # ID
    # --------------------------------------------------------

    if "id" not in df.columns:

        df["id"] = np.arange(
            1,
            len(df) + 1
        )

    # --------------------------------------------------------
    # NUMERIC COLUMNS
    # --------------------------------------------------------

    numeric_columns = [
        "vote_average",
        "vote_count",
        "popularity",
        "runtime",
        "budget",
        "revenue",
    ]

    for column in numeric_columns:

        if column not in df.columns:

            df[column] = 0

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).fillna(0)

    # --------------------------------------------------------
    # RELEASE DATE
    # --------------------------------------------------------

    if "release_date" not in df.columns:

        df["release_date"] = ""

    df["release_dt"] = pd.to_datetime(
        df["release_date"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # GENRES
    # --------------------------------------------------------

    if "genres" in df.columns:

        df["genres_list"] = (
            df["genres"]
            .apply(extract_names)
        )

    else:

        df["genres_list"] = [
            []
            for _ in range(len(df))
        ]

    # --------------------------------------------------------
    # KEYWORDS
    # --------------------------------------------------------

    if "keywords" in df.columns:

        df["keywords_list"] = (
            df["keywords"]
            .apply(extract_names)
        )

    else:

        df["keywords_list"] = [
            []
            for _ in range(len(df))
        ]

    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    df["title"] = (
        df["title"]
        .apply(clean_title)
    )

    # --------------------------------------------------------
    # POSTER
    # --------------------------------------------------------

    if "poster_path" in df.columns:

        df["poster"] = (
            df["poster_path"]
            .apply(poster_url)
        )

    else:

        df["poster"] = FALLBACK_IMAGE

    # --------------------------------------------------------
    # YEAR
    # --------------------------------------------------------

    df["year"] = (
        df["release_dt"]
        .dt.year
        .fillna(0)
        .astype(int)
    )

    # --------------------------------------------------------
    # SMART SCORE
    # --------------------------------------------------------

    df["score"] = df.apply(
        movie_match_score,
        axis=1
    )

    # --------------------------------------------------------
    # SEARCH TEXT
    # --------------------------------------------------------

    if "overview" in df.columns:

        overview_series = (
            df["overview"]
            .fillna("")
            .astype(str)
        )

    else:

        overview_series = pd.Series(
            [""] * len(df)
        )

    df["search_text"] = (
        df["title"]
        .fillna("")
        .astype(str)

        + " "

        + df["genres_list"]
        .apply(
            lambda x:
            " ".join(x)
        )

        + " "

        + df["keywords_list"]
        .apply(
            lambda x:
            " ".join(x)
        )

        + " "

        + overview_series
    ).str.lower()

    return df


# ============================================================
# LOAD DATASET
# ============================================================

try:

    movies = load_movies(
        DATA_FILE
    )

except Exception as exc:

    st.error(
        f"Could not load the movie dataset: {exc}"
    )

    st.stop()


# ============================================================
# RECOMMENDATION ENGINE
# ============================================================

def recommend_similar(
    movie,
    df,
    limit=8
):

    genres = set(
        movie.get(
            "genres_list",
            []
        )
    )

    keywords = set(
        movie.get(
            "keywords_list",
            []
        )
    )

    title_words = set(
        re.findall(
            r"[a-zA-Z]{3,}",
            safe_text(
                movie.get("title")
            ).lower()
        )
    )

    rows = []

    movie_id = movie.get(
        "id"
    )

    for _, row in df.iterrows():

        if row.get("id") == movie_id:
            continue

        row_genres = set(
            row.get(
                "genres_list",
                []
            )
        )

        row_keywords = set(
            row.get(
                "keywords_list",
                []
            )
        )

        row_title_words = set(
            re.findall(
                r"[a-zA-Z]{3,}",
                safe_text(
                    row.get("title")
                ).lower()
            )
        )

        genre_score = (
            len(
                genres
                & row_genres
            )
            * 4
        )

        keyword_score = (
            len(
                keywords
                & row_keywords
            )
            * 1.5
        )

        title_score = (
            len(
                title_words
                & row_title_words
            )
            * 0.5
        )

        quality_score = float(
            row.get(
                "score",
                0
            )
        )

        total_score = (
            genre_score
            + keyword_score
            + title_score
            + quality_score
        )

        rows.append(
            (
                total_score,
                row
            )
        )

    rows.sort(
        key=lambda x: x[0],
        reverse=True
    )

    if not rows:
        return df.head(0)

    return pd.DataFrame(
        [
            row
            for _, row in rows[:limit]
        ]
    )


# ============================================================
# MOOD -> GENRE
# ============================================================

def mood_genres(emotion):

    return {

        "Happy": [
            "Comedy",
            "Adventure",
            "Animation",
            "Family",
        ],

        "Sad": [
            "Drama",
            "Romance",
        ],

        "Surprised": [
            "Science Fiction",
            "Thriller",
            "Mystery",
            "Fantasy",
        ],

        "Angry": [
            "Action",
            "Crime",
            "War",
        ],

        "Neutral": [
            "Documentary",
            "History",
            "Western",
        ],

    }.get(
        emotion,
        []
    )


def mood_recommendations(
    df,
    emotion,
    limit=8
):

    wanted = {
        genre.lower()
        for genre
        in mood_genres(
            emotion
        )
    }

    if not wanted:

        return (
            df
            .sort_values(
                "score",
                ascending=False
            )
            .head(limit)
        )

    mask = df[
        "genres_list"
    ].apply(
        lambda genres:
        bool(
            wanted.intersection(
                {
                    str(g).lower()
                    for g in genres
                }
            )
        )
    )

    result = (
        df[mask]
        .sort_values(
            "score",
            ascending=False
        )
        .head(limit)
    )

    if result.empty:

        return (
            df
            .sort_values(
                "score",
                ascending=False
            )
            .head(limit)
        )

    return result


# ============================================================
# EMOTION DETECTION
# ============================================================

def detect_emotion(image_bytes):

    """
    Lightweight demo emotion detector.

    This uses OpenCV Haar cascades and heuristic rules.

    It is NOT a trained emotion-recognition model.
    """

    try:

        data = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            data,
            cv2.IMREAD_COLOR
        )

        if frame is None:

            return (
                "Neutral",
                0,
                None
            )

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        face_cascade = (
            cv2.CascadeClassifier(
                cv2.data.haarcascades
                + "haarcascade_frontalface_default.xml"
            )
        )

        smile_cascade = (
            cv2.CascadeClassifier(
                cv2.data.haarcascades
                + "haarcascade_smile.xml"
            )
        )

        eye_cascade = (
            cv2.CascadeClassifier(
                cv2.data.haarcascades
                + "haarcascade_eye.xml"
            )
        )

        faces = (
            face_cascade.detectMultiScale(
                gray,
                1.15,
                5,
                minSize=(80, 80)
            )
        )

        if len(faces) == 0:

            return (
                "Neutral",
                0,
                frame
            )

        x, y, w, h = max(
            faces,
            key=lambda box:
            box[2] * box[3]
        )

        face_gray = gray[
            y:y+h,
            x:x+w
        ]

        smiles = (
            smile_cascade.detectMultiScale(
                face_gray,
                1.6,
                15,
                minSize=(25, 15)
            )
        )

        eyes = (
            eye_cascade.detectMultiScale(
                face_gray,
                1.1,
                5,
                minSize=(18, 18)
            )
        )

        if len(smiles) > 0:

            emotion = "Happy"
            confidence = 92

        elif len(eyes) >= 2:

            emotion = "Surprised"
            confidence = 88

        elif len(eyes) == 0:

            emotion = "Sad"
            confidence = 78

        else:

            emotion = "Neutral"
            confidence = 90

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (31, 132, 255),
            2
        )

        cv2.putText(
            frame,
            f"{emotion} | heuristic {confidence}%",
            (
                x,
                max(
                    25,
                    y - 10
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (31, 132, 255),
            2
        )

        return (
            emotion,
            confidence,
            frame
        )

    except Exception:

        return (
            "Neutral",
            0,
            None
        )


# ============================================================
# CUSTOM UI CSS
# ============================================================

background = st.session_state.bg_url

if background:

    background_css = f"""
    .stApp {{
        background-image:
            linear-gradient(
                180deg,
                rgba(5,7,12,.90),
                rgba(5,7,12,.97) 65%,
                #05070c 100%
            ),
            url('{html.escape(background)}');

        background-size: cover;
        background-position: center top;
        background-attachment: fixed;
    }}
    """

else:

    background_css = """
    .stApp {

        background:
            radial-gradient(
                circle at 75% -10%,
                rgba(31,132,255,.16),
                transparent 30%
            ),

            radial-gradient(
                circle at 10% 20%,
                rgba(120,70,255,.10),
                transparent 25%
            ),

            #05070c;
    }
    """


st.markdown(
    f"""
<style>

@import url(
    'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

{background_css}


:root {{

    --blue:#1f84ff;
    --blue2:#4da3ff;
    --gold:#ffd166;

    --panel:#0e131e;
    --panel2:#151b29;

    --muted:#8993a8;
}}


html,
body,
[class*="css"] {{

    font-family:
        Inter,
        sans-serif;
}}


.stApp {{

    color:#f8fafc;
}}


.block-container {{

    max-width:1500px;

    padding-top:1rem;

    padding-bottom:4rem;
}}


h1,
h2,
h3,
h4 {{

    color:#fff !important;
}}


/* =========================================================
   SIDEBAR
   ========================================================= */

[data-testid="stSidebar"] {{

    background:
        linear-gradient(
            180deg,
            #090c13,
            #0c111b
        );

    border-right:
        1px solid
        rgba(255,255,255,.06);
}}


[data-testid="stSidebar"] * {{

    color:#e8edf6;
}}


/* =========================================================
   TOP NAVIGATION
   ========================================================= */

.platform-nav {{

    display:flex;

    justify-content:space-between;

    align-items:center;

    padding:
        13px
        18px;

    margin-bottom:
        20px;

    border:
        1px solid
        rgba(255,255,255,.08);

    border-radius:
        18px;

    background:
        rgba(10,14,22,.82);

    backdrop-filter:
        blur(18px);

    box-shadow:
        0 15px 50px
        rgba(0,0,0,.25);
}}


.brand {{

    display:flex;

    align-items:center;

    gap:10px;

    font-size:
        1.15rem;

    font-weight:
        800;
}}


.brand-mark {{

    display:grid;

    place-items:center;

    width:36px;

    height:36px;

    border-radius:
        11px;

    background:
        linear-gradient(
            135deg,
            #3aa0ff,
            #1757ff
        );

    box-shadow:
        0 8px 28px
        rgba(31,132,255,.3);
}}


.status {{

    color:#aab4c7;

    font-size:
        .82rem;
}}


.dot {{

    display:inline-block;

    width:7px;

    height:7px;

    border-radius:
        50%;

    background:
        #43d17b;

    box-shadow:
        0 0 12px
        #43d17b;

    margin-right:
        7px;
}}


/* =========================================================
   HERO
   ========================================================= */

.hero {{

    position:
        relative;

    overflow:
        hidden;

    min-height:
        360px;

    border-radius:
        25px;

    padding:
        42px;

    margin-bottom:
        22px;

    background:
        linear-gradient(
            90deg,
            rgba(3,5,10,.98) 0%,
            rgba(3,5,10,.78) 43%,
            rgba(3,5,10,.2) 100%
        ),
        var(--hero);

    background-size:
        cover;

    background-position:
        center;

    border:
        1px solid
        rgba(255,255,255,.08);

    box-shadow:
        0 30px 90px
        rgba(0,0,0,.38);
}}


.hero-content {{

    max-width:
        670px;

    padding-top:
        15px;
}}


.kicker {{

    color:
        #64aaff;

    text-transform:
        uppercase;

    letter-spacing:
        .18em;

    font-size:
        .72rem;

    font-weight:
        800;
}}


.hero h1 {{

    font-size:
        clamp(
            2.2rem,
            5vw,
            4.5rem
        );

    line-height:
        1;

    margin:
        .45rem
        0
        .75rem;
}}


.hero-copy {{

    color:
        #c7cfdf;

    line-height:
        1.7;

    font-size:
        1rem;

    max-width:
        620px;
}}


.pills {{

    display:
        flex;

    flex-wrap:
        wrap;

    gap:
        8px;

    margin:
        17px 0;
}}


.pill {{

    border:
        1px solid
        rgba(255,255,255,.1);

    background:
        rgba(255,255,255,.08);

    padding:
        6px 10px;

    border-radius:
        999px;

    color:
        #e8edf6;

    font-size:
        .78rem;
}}


/* =========================================================
   SECTION HEADINGS
   ========================================================= */

.section-head {{

    display:
        flex;

    align-items:
        end;

    justify-content:
        space-between;

    margin:
        29px
        0
        13px;
}}


.section-title {{

    font-size:
        1.5rem;

    font-weight:
        800;
}}


.section-sub {{

    color:
        var(--muted);

    font-size:
        .82rem;
}}


/* =========================================================
   METRICS
   ========================================================= */

.metric {{

    background:
        linear-gradient(
            180deg,
            #121824,
            #0d111a
        );

    border:
        1px solid
        rgba(255,255,255,.07);

    border-radius:
        17px;

    padding:
        18px;

    box-shadow:
        0 12px 30px
        rgba(0,0,0,.18);
}}


.metric-label {{

    color:
        #8c97ab;

    font-size:
        .78rem;
}}


.metric-value {{

    color:
        white;

    font-size:
        1.65rem;

    font-weight:
        800;

    margin-top:
        4px;
}}


/* =========================================================
   MOVIE CARDS
   ========================================================= */

.movie-card {{

    background:
        linear-gradient(
            180deg,
            #141a27,
            #0c1119
        );

    border:
        1px solid
        rgba(255,255,255,.07);

    border-radius:
        17px;

    overflow:
        hidden;

    box-shadow:
        0 12px 35px
        rgba(0,0,0,.22);

    transition:
        .2s ease;
}}


.movie-card:hover {{

    transform:
        translateY(-5px);

    border-color:
        rgba(31,132,255,.45);

    box-shadow:
        0 22px 50px
        rgba(0,0,0,.36);
}}


.movie-card img {{

    width:
        100%;

    aspect-ratio:
        2 / 3;

    object-fit:
        cover;

    display:
        block;
}}


.card-body {{

    padding:
        11px;
}}


.card-title {{

    color:
        #fff;

    font-weight:
        700;

    white-space:
        nowrap;

    overflow:
        hidden;

    text-overflow:
        ellipsis;
}}


.card-meta {{

    color:
        #94a0b5;

    font-size:
        .76rem;

    margin-top:
        4px;
}}


.rating {{

    color:
        #ffd166;

    font-weight:
        700;
}}


.genre-chip {{

    display:
        inline-block;

    padding:
        3px 7px;

    border-radius:
        999px;

    background:
        rgba(31,132,255,.12);

    color:
        #7dbbff;

    font-size:
        .68rem;

    margin:
        5px 3px 0 0;
}}


/* =========================================================
   SEARCH
   ========================================================= */

.search-shell {{

    padding:
        7px;

    border-radius:
        16px;

    background:
        linear-gradient(
            135deg,
            rgba(31,132,255,.17),
            rgba(255,255,255,.03)
        );

    border:
        1px solid
        rgba(255,255,255,.08);
}}


.search-shell input {{

    color:
        white !important;
}}


/* =========================================================
   INFORMATION BOX
   ========================================================= */

.info-box {{

    padding:
        14px 16px;

    border:
        1px solid
        rgba(255,255,255,.08);

    border-radius:
        15px;

    background:
        rgba(255,255,255,.035);

    color:
        #b9c3d5;

    line-height:
        1.55;
}}


/* =========================================================
   BUTTONS
   ========================================================= */

.stButton > button {{

    border-radius:
        10px !important;

    border:
        1px solid
        rgba(255,255,255,.09) !important;

    background:
        #121927 !important;

    color:
        #f7f9fc !important;

    font-weight:
        600 !important;
}}


.stButton > button:hover {{

    border-color:
        rgba(31,132,255,.6) !important;

    color:
        #fff !important;
}}


</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "# 🎬 CineMind"
    )

    st.caption(
        "AI-powered movie discovery"
    )

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Discover",
            "Mood AI",
            "My Watchlist",
        ],
        index=[
            "Home",
            "Discover",
            "Mood AI",
            "My Watchlist",
        ].index(
            st.session_state.active_page
        ),
    )

    st.session_state.active_page = page

    st.markdown(
        "### Filters"
    )

    all_genres = sorted(
        {
            genre
            for genres
            in movies["genres_list"]
            for genre in genres
        }
    )

    selected_genre = st.selectbox(
        "Genre",
        [
            "All"
        ] + all_genres,
        index=0,
    )

    st.session_state.selected_genre = (
        selected_genre
    )

    min_rating = st.slider(
        "Minimum rating",
        0.0,
        10.0,
        0.0,
        0.5,
    )

    sort_by = st.selectbox(
        "Sort by",
        [
            "Smart Score",
            "Rating",
            "Popularity",
            "Newest",
        ],
    )

    st.markdown("---")

    if st.button(
        "↻ Refresh recommendations",
        use_container_width=True,
    ):

        st.rerun()

    if (
        st.session_state.bg_url
        and st.button(
            "✕ Clear ambient theme",
            use_container_width=True,
        )
    ):

        st.session_state.bg_url = None

        st.rerun()

    st.markdown("---")

    st.caption(
        "CineMind UI • Streamlit"
    )


# ============================================================
# TOP NAVIGATION
# ============================================================

st.markdown(
    """
<div class="platform-nav">

    <div class="brand">

        <span class="brand-mark">
            🎬
        </span>

        CineMind

        <span
            style="
                color:#6b7486;
                font-weight:500;
            "
        >
            AI MOVIES
        </span>

    </div>

    <div class="status">

        <span class="dot"></span>

        Recommendation engine online

    </div>

</div>
""",
    unsafe_allow_html=True
)


# ============================================================
# FILTER DATA
# ============================================================

filtered = movies.copy()


if selected_genre != "All":

    filtered = filtered[
        filtered["genres_list"].apply(
            lambda genres:
            selected_genre
            in genres
        )
    ]


filtered = filtered[
    filtered["vote_average"]
    >= min_rating
]


if sort_by == "Rating":

    filtered = filtered.sort_values(
        [
            "vote_average",
            "vote_count",
        ],
        ascending=False,
    )

elif sort_by == "Popularity":

    filtered = filtered.sort_values(
        "popularity",
        ascending=False,
    )

elif sort_by == "Newest":

    filtered = filtered.sort_values(
        "release_dt",
        ascending=False,
        na_position="last",
    )

else:

    filtered = filtered.sort_values(
        "score",
        ascending=False,
    )


# ============================================================
# MOVIE CARD
# ============================================================

def movie_card(
    row,
    key_prefix="card"
):

    movie_id = str(
        row.get(
            "id",
            random.randint(
                1,
                999999
            )
        )
    )

    title = clean_title(
        row.get("title")
    )

    poster = poster_url(
        row.get("poster")
    )

    genres = row.get(
        "genres_list",
        []
    )

    rating = float(
        row.get(
            "vote_average",
            0
        )
    )

    year = row.get(
        "year",
        0
    )

    if not year:

        year = year_from_date(
            row.get(
                "release_date"
            )
        )

    genre_html = ""

    for genre in genres[:3]:

        genre_html += (
            '<span class="genre-chip">'
            + html.escape(
                str(genre)
            )
            + "</span>"
        )

    st.markdown(
        f"""
        <div class="movie-card">

            <img
                src="{html.escape(poster)}"
                alt="{html.escape(title)}"
            >

            <div class="card-body">

                <div class="card-title">
                    {html.escape(title)}
                </div>

                <div class="card-meta">

                    {year}

                    &nbsp; • &nbsp;

                    <span class="rating">
                        ★ {rating:.1f}
                    </span>

                </div>

                <div>
                    {genre_html}
                </div>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    button1, button2 = st.columns(2)

    with button1:

        if st.button(
            "Details",
            key=(
                f"detail_"
                f"{key_prefix}_"
                f"{movie_id}"
            ),
            use_container_width=True,
        ):

            st.session_state.focused_movie = (
                row.to_dict()
            )

            st.rerun()

    with button2:

        in_list = (
            title
            in st.session_state.watchlist
        )

        button_label = (
            "✓ Saved"
            if in_list
            else "+ Save"
        )

        if st.button(
            button_label,
            key=(
                f"save_"
                f"{key_prefix}_"
                f"{movie_id}"
            ),
            use_container_width=True,
        ):

            if in_list:

                st.session_state.watchlist.remove(
                    title
                )

            else:

                st.session_state.watchlist.append(
                    title
                )

            st.rerun()


# ============================================================
# MOVIE GRID
# ============================================================

def render_grid(
    df,
    title="Movies",
    subtitle=None,
    limit=8,
    key_prefix="grid"
):

    if df.empty:

        st.info(
            "No movies match the current filters."
        )

        return

    st.markdown(
        f"""
        <div class="section-head">

            <div>

                <div class="section-title">
                    {html.escape(title)}
                </div>

                <div class="section-sub">
                    {html.escape(
                        subtitle
                        or "Curated for you"
                    )}
                </div>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    rows = list(
        df.head(limit).iterrows()
    )

    columns = st.columns(4)

    for index, (_, row) in enumerate(rows):

        with columns[
            index % 4
        ]:

            movie_card(
                row,
                f"{key_prefix}_{index}"
            )


# ============================================================
# MOVIE DETAILS
# ============================================================

def render_details(movie):

    title = clean_title(
        movie.get("title")
    )

    poster = poster_url(
        movie.get("poster")
    )

    rating = float(
        movie.get(
            "vote_average",
            0
        )
    )

    genres = movie.get(
        "genres_list",
        []
    )

    overview = safe_text(
        movie.get("overview"),
        "No description available."
    )

    st.markdown(
        "## 🎬 Movie Details"
    )

    left, right = st.columns(
        [1, 2]
    )

    with left:

        st.image(
            poster,
            use_container_width=True
        )

    with right:

        st.markdown(
            f"# {html.escape(title)}"
        )

        runtime = movie.get(
            "runtime",
            0
        )

        runtime_text = (
            f"{int(runtime)} min"
            if runtime
            else "—"
        )

        st.markdown(
            f"""
            **★ {rating:.1f}/10**

            • **{movie.get('year') or '—'}**

            • **{runtime_text}**
            """
        )

        if genres:

            st.markdown(
                "**Genres:** "
                + ", ".join(
                    map(
                        str,
                        genres
                    )
                )
            )

        st.markdown(
            "### Story"
        )

        st.write(
            overview
        )

        if movie.get(
            "director"
        ):

            st.write(
                "**Director:** "
                + str(
                    movie.get(
                        "director"
                    )
                )
            )

        if movie.get(
            "cast"
        ):

            st.write(
                "**Cast:** "
                + str(
                    movie.get(
                        "cast"
                    )
                )
            )

        c1, c2, c3 = st.columns(3)

        with c1:

            if st.button(
                "▶ Play Trailer",
                use_container_width=True,
                key="detail_trailer",
            ):

                st.info(
                    "Trailer playback is a UI placeholder. "
                    "Connect an official trailer URL/API "
                    "for production use."
                )

        with c2:

            saved = (
                title
                in st.session_state.watchlist
            )

            if st.button(
                (
                    "✓ Saved"
                    if saved
                    else "+ Watchlist"
                ),
                use_container_width=True,
                key="detail_save",
            ):

                if saved:

                    st.session_state.watchlist.remove(
                        title
                    )

                else:

                    st.session_state.watchlist.append(
                        title
                    )

                st.rerun()

        with c3:

            if st.button(
                "✨ Ambient",
                use_container_width=True,
                key="detail_ambient",
            ):

                st.session_state.bg_url = (
                    poster
                )

                st.rerun()

    similar = recommend_similar(
        movie,
        movies,
        8
    )

    render_grid(
        similar,
        "Because you watched this",
        "Content-based recommendations",
        8,
        "similar"
    )

    if st.button(
        "← Back",
        key="detail_back"
    ):

        st.session_state.focused_movie = None

        st.rerun()


# ============================================================
# DETAIL VIEW
# ============================================================

if (
    st.session_state.focused_movie
    is not None
):

    render_details(
        st.session_state.focused_movie
    )

    st.stop()


# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":

    if filtered.empty:

        st.warning(
            "No titles available with "
            "the current filters."
        )

        st.stop()

    featured = filtered.iloc[0]

    hero_title = clean_title(
        featured["title"]
    )

    hero_poster = poster_url(
        featured["poster"]
    )

    hero_genres = featured.get(
        "genres_list",
        []
    )

    hero_overview = safe_text(
        featured.get("overview"),
        "Discover your next favourite movie with CineMind."
    )

    hero_genres_html = ""

    for genre in hero_genres[:3]:

        hero_genres_html += (
            f"""
            <span class="pill">
                {html.escape(str(genre))}
            </span>
            """
        )

    st.markdown(
        f"""
        <div
            class="hero"
            style="
                --hero:url(
                    '{html.escape(hero_poster)}'
                )
            "
        >

            <div class="hero-content">

                <div class="kicker">
                    Featured recommendation
                </div>

                <h1>
                    {html.escape(hero_title)}
                </h1>

                <div class="pills">

                    <span class="pill">
                        ★
                        {float(
                            featured.get(
                                'vote_average',
                                0
                            )
                        ):.1f}/10
                    </span>

                    <span class="pill">
                        {featured.get(
                            'year'
                        ) or 'New'}
                    </span>

                    {hero_genres_html}

                </div>

                <div class="hero-copy">

                    {html.escape(
                        hero_overview[:420]
                    )}

                </div>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    metrics = [

        (
            "Titles",
            len(movies)
        ),

        (
            "Genres",
            len(all_genres)
        ),

        (
            "Avg. Rating",
            f"{movies['vote_average'].mean():.1f}"
        ),

        (
            "My Watchlist",
            len(
                st.session_state.watchlist
            )
        ),
    ]

    metric_columns = [
        c1,
        c2,
        c3,
        c4,
    ]

    for column, (label, value) in zip(
        metric_columns,
        metrics
    ):

        with column:

            st.markdown(
                f"""
                <div class="metric">

                    <div class="metric-label">
                        {label}
                    </div>

                    <div class="metric-value">
                        {value}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )

    # --------------------------------------------------------
    # SEARCH
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="section-head">

            <div>

                <div class="section-title">
                    Find your next movie
                </div>

                <div class="section-sub">
                    Search titles, genres and descriptions
                </div>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="search-shell">',
        unsafe_allow_html=True
    )

    query = st.text_input(
        "Search",
        placeholder=(
            "Try: action, space, comedy, Batman..."
        ),
        label_visibility="collapsed"
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )

    if query.strip():

        q = query.lower().strip()

        search_result = movies[
            movies["search_text"].str.contains(
                re.escape(q),
                regex=True,
                na=False
            )
        ]

        render_grid(
            search_result,
            f"Search results for “{query}”",
            "Matching titles and metadata",
            12,
            "search"
        )

    else:

        # ----------------------------------------------------
        # TOP PICKS
        # ----------------------------------------------------

        render_grid(
            filtered,
            "Top picks for you",
            "Smart score • rating • popularity",
            8,
            "home_top"
        )

        # ----------------------------------------------------
        # TRENDING
        # ----------------------------------------------------

        trending = (
            movies
            .sort_values(
                "popularity",
                ascending=False
            )
        )

        render_grid(
            trending,
            "Trending now",
            "Based on dataset popularity",
            8,
            "trending"
        )

        # ----------------------------------------------------
        # NEW ARRIVALS
        # ----------------------------------------------------

        newest = (
            movies
            .sort_values(
                "release_dt",
                ascending=False,
                na_position="last"
            )
        )

        render_grid(
            newest,
            "New arrivals",
            "Most recent release dates in your dataset",
            8,
            "new"
        )


# ============================================================
# DISCOVER PAGE
# ============================================================

elif page == "Discover":

    st.markdown(
        "# 🔎 Discover"
    )

    st.markdown(
        """
        <div class="info-box">

            Use the sidebar to filter by
            genre, minimum rating and
            sorting method.

            The recommendation score combines
            rating quality, vote count and popularity.

        </div>
        """,
        unsafe_allow_html=True
    )

    render_grid(
        filtered,
        "Your filtered library",
        f"{len(filtered)} titles available",
        16,
        "discover"
    )


# ============================================================
# MOOD AI PAGE
# ============================================================

elif page == "Mood AI":

    st.markdown(
        "# 🧠 Mood AI"
    )

    st.markdown(
        """
        <div class="info-box">

            Take a snapshot and CineMind will
            use a lightweight OpenCV Haar-cascade
            heuristic to estimate a mood.

            This is a demo classifier, not a
            medical or production emotion-recognition model.

        </div>
        """,
        unsafe_allow_html=True
    )

    camera = st.camera_input(
        "Take a snapshot",
        key="mood_camera"
    )

    if camera:

        emotion, confidence, annotated = (
            detect_emotion(
                camera.getvalue()
            )
        )

        st.markdown(
            f"""
            ### Detected mood:
            **{emotion}**
            """
        )

        if confidence:

            st.caption(
                "Heuristic confidence indicator: "
                f"{confidence}%"
            )

        if annotated is not None:

            st.image(
                cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Camera analysis",
                use_container_width=True
            )

        recommended_genres = mood_genres(
            emotion
        )

        st.markdown(
            "**Recommended genres:** "
            + (
                ", ".join(
                    recommended_genres
                )
                if recommended_genres
                else "General recommendations"
            )
        )

        render_grid(
            mood_recommendations(
                movies,
                emotion,
                12
            ),
            f"Movies for a {emotion.lower()} mood",
            "Mood-to-genre recommendations",
            12,
            "mood"
        )

    # --------------------------------------------------------
    # VOICE SEARCH
    # --------------------------------------------------------

    st.markdown("---")

    st.markdown(
        "### 🎙️ Voice search"
    )

    if sr is None:

        st.warning(
            "SpeechRecognition is not installed. "
            "Install it with "
            "`pip install SpeechRecognition`."
        )

        st.caption(
            "For cloud deployment, browser microphone "
            "capture is recommended instead of a "
            "server-side microphone."
        )

    else:

        if st.button(
            "🎙️ Start listening",
            use_container_width=False
        ):

            try:

                recognizer = sr.Recognizer()

                with sr.Microphone() as source:

                    st.info(
                        "Listening… speak a movie "
                        "title or genre."
                    )

                    audio = recognizer.listen(
                        source,
                        timeout=5,
                        phrase_time_limit=7
                    )

                spoken = (
                    recognizer
                    .recognize_google(
                        audio
                    )
                )

                st.session_state.voice_query = (
                    spoken
                )

                st.success(
                    f"Heard: {spoken}"
                )

            except Exception as exc:

                st.error(
                    "Voice input could not "
                    f"be completed: {exc}"
                )

        if st.session_state.voice_query:

            q = (
                st.session_state.voice_query
                .lower()
            )

            voice_results = movies[
                movies["search_text"].str.contains(
                    re.escape(q),
                    regex=True,
                    na=False
                )
            ]

            if voice_results.empty:

                voice_results = movies[
                    movies["search_text"].apply(
                        lambda text:
                        any(
                            word in text
                            for word
                            in q.split()
                            if len(word) > 2
                        )
                    )
                ]

            render_grid(
                voice_results,
                (
                    "Voice results: "
                    + st.session_state.voice_query
                ),
                "Speech-to-text search",
                12,
                "voice"
            )


# ============================================================
# WATCHLIST PAGE
# ============================================================

else:

    st.markdown(
        "# ❤️ My Watchlist"
    )

    if not st.session_state.watchlist:

        st.markdown(
            """
            <div class="info-box">

                Your watchlist is empty.

                Use the <b>+ Save</b> button
                on any movie to add it here.

                This watchlist is session-based
                and resets when the Streamlit
                session ends.

            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        watch = movies[
            movies["title"].isin(
                st.session_state.watchlist
            )
        ]

        render_grid(
            watch,
            "Saved movies",
            (
                f"{len(watch)} titles saved "
                "in this session"
            ),
            20,
            "watchlist"
        )

        if st.button(
            "Clear watchlist",
            use_container_width=False
        ):

            st.session_state.watchlist = []

            st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "CineMind • AI Movie Recommender • "
    "Built with Streamlit • "
    "Recommendation results depend on "
    "the supplied movie dataset."
)
