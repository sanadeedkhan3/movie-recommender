"""Hybrid movie recommender: ratings-based similarity plus genre similarity."""
import io
import ssl
import urllib.request
import zipfile
from pathlib import Path
import certifi
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

def load_data():
    """Read MovieLens, downloading it on the first run."""
    if not (DATA / "ratings.csv").exists():
        DATA.mkdir(exist_ok=True)
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(URL, timeout=60, context=context) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        for name in ("ratings.csv", "movies.csv"):
            (DATA / name).write_bytes(z.read(f"ml-latest-small/{name}"))
    return pd.read_csv(DATA / "ratings.csv"), pd.read_csv(DATA / "movies.csv")

def cosine(m):
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    unit = m / np.where(norm == 0, 1, norm)
    return unit @ unit.T

class Recommender:
    def __init__(self, ratings, movies, alpha=0.9):
        self.alpha = alpha
        self.movies = movies.reset_index(drop=True)
        self.index = {m: i for i, m in enumerate(self.movies.movieId)}
        liked = ratings[ratings.rating >= 4]
        users = {u: i for i, u in enumerate(liked.userId.unique())}
        matrix = np.zeros((len(self.movies), len(users)), dtype=np.float32)
        matrix[liked.movieId.map(self.index), liked.userId.map(users)] = 1
        self.popularity = matrix.sum(axis=1)
        common = matrix @ matrix.T
        # Shrink similarities that rest on only a few shared users
        self.collab = cosine(matrix) * common / (common + 10)
        genres = self.movies.genres.str.get_dummies("|").to_numpy(np.float32)
        self.content = cosine(genres)

    def scores(self, chosen):
        """Score every film against the chosen film positions."""
        c = self.collab[chosen].mean(axis=0)
        c = c / (c.max() or 1)
        g = self.content[chosen].mean(axis=0)
        s = self.alpha * c + (1 - self.alpha) * g
        s[chosen] = -np.inf
        return s

    def recommend(self, titles, n=10):
        pos = {t: i for i, t in enumerate(self.movies.title)}
        chosen = [pos[t] for t in titles]
        if not chosen:
            return []
        out = []
        for i in np.argsort(-self.scores(chosen))[:n]:
            link = self.alpha * self.collab[chosen, i] + (1 - self.alpha) * self.content[chosen, i]
            out.append({"Title": self.movies.title[i], "Genres": self.movies.genres[i].replace("|", ", "),
                        "Because you liked": self.movies.title[chosen[int(np.argmax(link))]]})
        return out
