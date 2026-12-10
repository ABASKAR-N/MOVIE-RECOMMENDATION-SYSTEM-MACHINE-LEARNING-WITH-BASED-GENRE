from streamlit.testing.v1 import AppTest
import app


def test_dataset_loads_cleanly():
    df = app.load_data()
    assert not df.empty
    assert len(df) == 20
    for col in ("title", "genres_list", "keywords_list", "director", "cast", "poster_path"):
        assert col in df.columns
    assert not (df["director"] == "N/A").all()


def test_hybrid_recommendations_and_personalization():
    df = app.load_data()
    tfidf, sim, quality = app.build_recommender_model(df, tuple(df["title"]))
    assert tfidf is not None and sim is not None and quality is not None

    recs = app.get_similar_movies(df, sim, quality, "Inception", limit=4)
    assert len(recs) == 4
    assert "Inception" not in recs["title"].tolist()
    assert recs["match_score"].between(1, 99).all()

    personal = app.get_personalized_recommendations(df, tfidf, quality, ["Toy Story"], limit=4)
    assert len(personal) == 4
    assert "Toy Story" not in personal["title"].tolist()
    assert "Spirited Away" in personal["title"].tolist()


def test_fuzzy_search_handles_typos_and_directors():
    df = app.load_data()
    typo_hits = app.search_movies(df, "Incpetion")
    assert not typo_hits.empty
    assert typo_hits.iloc[0]["title"] == "Inception"

    director_hits = app.search_movies(df, "Nolan")
    assert {"Inception", "Interstellar", "The Dark Knight"}.issubset(set(director_hits["title"]))


def test_helpers():
    assert app.safe_poster_url("https://example.com/p.jpg") == "https://example.com/p.jpg"
    assert app.safe_poster_url("N/A") == app.FALLBACK_IMAGE
    assert app.format_match_pct(8.5, 10.0) == 85.0
    assert app.format_match_pct(15.0, 10.0) == 100.0


def test_opencv_cascades_and_pyaudio_available():
    import sys
    import cv2
    import speech_recognition as sr

    assert hasattr(cv2, "CascadeClassifier")
    for xml in (
        "haarcascade_frontalface_default.xml",
        "haarcascade_eye.xml",
        "haarcascade_smile.xml",
    ):
        clf = cv2.CascadeClassifier(cv2.data.haarcascades + xml)
        assert not clf.empty(), f"Failed to load {xml}"

    if sys.platform == "win32":
        pa = sr.Microphone.get_pyaudio()
        assert pa is not None


def test_streamlit_ui_flows():
    at = AppTest.from_file("app.py", default_timeout=15).run()
    assert not at.exception
    assert len(at.subheader) > 0

    # Fuzzy search + Play -> Detail view -> Continue Watching -> Watchlist
    at.text_input[0].input("Incpetion").run()
    assert not at.exception
    play_btns = [b for b in at.button if b.label == "▶ Play"]
    assert len(play_btns) >= 1
    play_btns[0].click().run()
    assert not at.exception
    assert at.session_state["focused_movie"]["title"] == "Inception"
    assert "Inception" in at.session_state["continue_watching"]

    wl_btn = [b for b in at.button if "Add Watchlist" in b.label][0]
    wl_btn.click().run()
    assert not at.exception
    assert "Inception" in at.session_state["watchlist"]

    # Back to dashboard and clear search shows Recommended For You
    back_btn = [b for b in at.button if "Back to Dashboard" in b.label][0]
    back_btn.click().run()
    assert not at.exception
    at.text_input[0].input("").run()
    assert not at.exception
    assert any("Recommended For You" in sh.value for sh in at.subheader)

    # Toggle Emotion and Voice tools
    [b for b in at.button if "Emotion" in b.label][0].click().run()
    assert not at.exception
    assert at.session_state["ai_tool"] == "emotion"

    [b for b in at.button if "Voice" in b.label][0].click().run()
    assert not at.exception
    assert at.session_state["ai_tool"] == "voice"
