# MovieRec

MovieRec is a Streamlit app with two ways to explore movie recommendations:

- **Global TMDB Engine** searches the online TMDB catalog and looks for recommendations from one or more films.
- **Machine Learning Lab** uses local MovieLens 100K data and precomputed item similarities. Choose this mode to explore the local recommender without relying on live search results.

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
