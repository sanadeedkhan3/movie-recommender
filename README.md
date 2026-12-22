# 🎬 Movie Recommender

A small web app that suggests films from a few you like, and tells you **why** it chose each one. Built with Python, pandas and Streamlit on the MovieLens dataset.

## How it works

1. Pick the films you like.
2. The system finds films liked by the same people (collaborative filtering) and films with similar genres (content-based filtering).
3. It combines both scores and shows the top suggestions, each with the film that led to it.

## Results

Tested on 592 users by hiding one liked film each and checking whether it appeared in the top 10:

| Method | Hit rate@10 |
| --- | --- |
| Most popular films | 10.3% |
| This recommender | 17.6% |

Ratings drive almost all of the accuracy. Genres alone performed very poorly.

## Run it

**Windows:** double-click `run.bat`. It installs everything and opens the app in your browser. Keep the black window open while using the app.

**Manual:**

```
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m streamlit run app.py
```

On macOS or Linux, use `python3` for the first command and `venv/bin/python` for the others.

Needs Python 3.12 or newer and internet on the first run. The data downloads automatically. If that fails, download [ml-latest-small](https://grouplens.org/datasets/movielens/latest/) and put `ratings.csv` and `movies.csv` in a `data` folder.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Web app |
| `recommender.py` | The recommendation model |
| `evaluate.py` | Compares the model with the popularity baseline |
| `tests/` | Automated tests (`venv\Scripts\python -m pytest`) |

## Data

[MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/) by GroupLens: 100,836 ratings, 9,742 films, 610 users. The data is not included in this repository.
