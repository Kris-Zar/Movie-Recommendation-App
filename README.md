<div align="center">

# 🎬 MovieRec

**What would you watch after Toy Story?**

[![Launch MovieRec](https://img.shields.io/badge/Launch_MovieRec-E62B53?style=for-the-badge&logo=streamlit&logoColor=white)](https://movie-recommendation-app-5j2pzqbjz6wsfpwnjcsuul.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-13192B?style=for-the-badge&logo=python)](app.py)
[![MovieLens](https://img.shields.io/badge/MovieLens-100K-283755?style=for-the-badge)](movie_recommender/)
[![TMDB](https://img.shields.io/badge/TMDB-13192B?style=for-the-badge&logo=themoviedatabase)](#build-a-double-feature)

[Try the experiment](#the-toy-story-experiment) · [Compare engines](#choose-an-engine) · [Ranking logic](#how-films-make-the-list) · [Run locally](#run-locally)

</div>

MovieRec gives you two ways to pick your next film. Explore the live TMDB catalog with a few favorites, or see which movies have similar audience rating patterns in MovieLens 100K.

[![MovieRec home screen with genre, year and rating filters and a row of movie posters](docs/movierec-home.jpg)](https://movie-recommendation-app-5j2pzqbjz6wsfpwnjcsuul.streamlit.app/)

## The Toy Story experiment

The live demo returned **Star Trek: First Contact**, **Twister** and **Fargo** among the suggestions for *Toy Story (1995)*. Why would a family comedy lead to a crime drama? The local engine compares audience ratings, so films can end up close together even when their plots have little in common.

1. Open [MovieRec](https://movie-recommendation-app-5j2pzqbjz6wsfpwnjcsuul.streamlit.app/) and select **Get Recommendations**.
2. Choose **Machine Learning Lab** and select **Toy Story (1995)**.
3. Set the count to **12** and click **Run Collaborative Filtering**.

![Live MovieLens results for Toy Story showing Star Trek First Contact, Twister and Fargo](docs/movierec-lab.jpg)

## Choose an engine

| | 🌍 Global TMDB Engine | 🔬 Machine Learning Lab |
|---|---|---|
| Start with | One film or several favorites | One movie from the local catalog |
| Recommendation source | TMDB recommendations or similar films | Precomputed item similarities from MovieLens 100K |
| Best for | Discovering recent releases and combining tastes | Exploring how collaborative filtering works |
| Connectivity | Requires TMDB access | Local ranking works without live search. Posters may need internet access. |

### Build a double feature

Try **Inception** in **Single Movie Inspiration**. Switch between **Viewer Taste & Affinity** and **Storyline, Plot & Keyword Match** to compare the two TMDB lists. Then open **Multi-Movie Taste Profile** and add **Interstellar**. Which suggestions survive when both films have a vote?

## How films make the list

```mermaid
flowchart TD
    A[Choose a film or favorites] --> B{Engine}
    B -->|MovieLens| C[Look up item similarities]
    C --> D[Exclude the seed and take top K]
    B -->|TMDB| E[Fetch related titles]
    E --> F[Filter one list or combine several]
    D --> G[Movie cards]
    F --> G
    style B fill:#192239,color:#fff,stroke:#ef476f
    style G fill:#bb2148,color:#fff,stroke:#ef476f
```

**Local ranking.** The [Streamlit app](app.py) sorts the selected movie’s similarity scores, removes the movie itself and keeps the requested number of IDs. It then looks up those IDs in the metadata table. Card order can differ from similarity rank, and the stars on each card show a movie rating.

**Multiple favorites.** Each seed contributes up to 20 TMDB recommendations. The app adds points for each appearance using the candidate’s position and rating.

```text
points per appearance = 20 − zero-based rank + 1.5 × TMDB rating
```

For example, a film rated 8.0 earns 32 points in first place and 28 in fifth. If it appears in those positions on two lists, it earns **60 points**. That rewards films that connect several favorites.

## Run locally

```bash
git clone https://github.com/Kris-Zar/Movie-Recommendation-App.git
cd Movie-Recommendation-App
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows Command Prompt or `source .venv/bin/activate` on macOS/Linux. Then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

In the app, open the recommendations screen and choose an engine. For a quick check, search for **Inception** in the global engine or choose a benchmark title in the Machine Learning Lab.

## Project files

- [app.py](app.py): Streamlit UI, TMDB requests, and recommendation logic.
- [movie_recommender/](movie_recommender/): movie metadata, similarity and rating matrices, and global mean loaded by the local engine.
- [assets/](assets/): bundled UI images and posters.

Global search needs an internet connection and working TMDB credentials. For your own deployment, provide `TMDB_API_KEY` through Streamlit secrets and keep the secret file out of Git. Remote images or trailers may also need an internet connection. Use only trusted model files: Joblib pickle files can execute code when loaded.


---

[Open MovieRec](https://movie-recommendation-app-5j2pzqbjz6wsfpwnjcsuul.streamlit.app/) · [Kris-Zar](https://github.com/Kris-Zar) · [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/)

This product uses the TMDB API but is not endorsed or certified by TMDB.
