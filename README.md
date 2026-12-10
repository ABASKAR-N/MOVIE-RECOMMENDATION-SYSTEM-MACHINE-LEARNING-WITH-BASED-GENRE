# 🎬 AI Movie Recommender

A Movie Recommendation App powered by **Hybrid Machine Learning** (Weighted TF-IDF + Bayesian Quality Scoring), **Fuzzy Search** (RapidFuzz), **Computer Vision** (OpenCV), and **Voice Command** (SpeechRecognition).

## Features
- **Hybrid ML Recommendations**: Weighted TF-IDF cosine similarity across genres, keywords, director, cast, tagline, and overview blended with Bayesian quality scoring, plus a personalized **Recommended For You** row driven by your Watchlist and Continue Watching history.
- **Typo-Tolerant Fuzzy Search**: Instant matching across movie titles, genres, keywords, directors, and cast using RapidFuzz.
- **Emotion Engine**: Analyzes facial features via webcam (with CLAHE contrast enhancement) and recommends movies matched to your mood (`Happy`, `Sad`, `Surprised`, `Angry`, `Neutral`).
- **Voice Command**: Supports in-browser audio recording out of the box (no PyAudio required) as well as optional desktop microphone input.
- **Interactive OTT UI**: Filter by genre, switch between `Top Rated`, `Trending`, and `New Arrivals`, manage your Watchlist, and inspect movie details.

## Setup & Run

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   # Optional (for desktop microphone fallback only):
   pip install pyaudio
   ```

2. **Run Application**
   ```bash
   streamlit run app.py
   ```

3. **Run Tests**
   ```bash
   pytest -v
   ```

## Tech Stack
- **Python 3.11+**
- **Streamlit** (Frontend & Browser Audio/Camera Inputs)
- **scikit-learn** (TF-IDF Vectorization & Cosine Similarity)
- **RapidFuzz** (Fuzzy Search)
- **OpenCV** (Vision & CLAHE Face/Eye/Smile Detection)
- **SpeechRecognition** (Voice Search)
- **Pandas & NumPy** (Data Processing)
