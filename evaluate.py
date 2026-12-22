"""Hide one liked film per user and check whether it appears in the top 10."""
import numpy as np
from recommender import Recommender, load_data

def split(ratings, seed=42):
    liked = ratings[ratings.rating >= 4]
    liked = liked[liked.groupby("userId").movieId.transform("size") >= 7]
    held = liked.groupby("userId").sample(2, random_state=seed)
    val = held.groupby("userId").head(1)
    test = held.drop(val.index)
    return ratings.drop(held.index), val, test

def hit_rate(model, train, held, score_fn, k=10):
    liked = train[train.rating >= 4].groupby("userId").movieId.apply(list)
    seen = train.groupby("userId").movieId.apply(list)
    hits = 0
    for user, movie in zip(held.userId, held.movieId):
        s = score_fn([model.index[m] for m in liked[user]]).astype(float)
        s[[model.index[m] for m in seen[user]]] = -np.inf
        hits += model.index[movie] in np.argsort(-s)[:k]
    return hits / len(held)

def main():
    ratings, movies = load_data()
    train, val, test = split(ratings)
    model = Recommender(ratings=train, movies=movies)
    results = {}
    for alpha in (0.0, 0.5, 0.7, 0.9, 1.0):
        model.alpha = alpha
        results[alpha] = hit_rate(model, train, val, model.scores)
        print(f"validation alpha={alpha}: {results[alpha]:.3f}")
    model.alpha = max(results, key=results.get)
    print(f"Test users: {len(test)}  best alpha: {model.alpha}")
    print(f"Popularity baseline hit rate@10: {hit_rate(model, train, test, lambda c: model.popularity):.3f}")
    print(f"Recommender hit rate@10:         {hit_rate(model, train, test, model.scores):.3f}")

if __name__ == "__main__":
    main()
