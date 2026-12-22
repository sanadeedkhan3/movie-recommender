import pandas as pd
from recommender import Recommender

movies = pd.DataFrame({"movieId": [1, 2, 3], "title": ["A", "B", "C"],
                       "genres": ["Action", "Action", "Romance"]})
ratings = pd.DataFrame({"userId": [1, 1, 2, 2], "movieId": [1, 2, 1, 2], "rating": [5, 5, 4, 4]})

def test_similar_film_ranks_first():
    assert Recommender(ratings, movies).recommend(["A"], 2)[0]["Title"] == "B"

def test_chosen_film_not_repeated():
    assert "A" not in [r["Title"] for r in Recommender(ratings, movies).recommend(["A"], 2)]

def test_no_choice_gives_nothing():
    assert Recommender(ratings, movies).recommend([]) == []
