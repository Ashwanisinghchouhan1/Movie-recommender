# Movie Recommender System

A user-based collaborative filtering recommender built with NumPy, Pandas, Matplotlib and Seaborn. Given a user ID, it predicts ratings for movies the user hasn't seen and suggests the top 10.

## Features

- Builds a user x movie ratings matrix from the MovieLens dataset
- Mean-centers ratings so strict and generous raters are compared fairly
- Computes user-to-user similarity with NumPy (mean-centered cosine similarity, equivalent to Pearson correlation)
- Predicts ratings from the 30 most similar users and clips them to the 0.5 to 5.0 MovieLens scale
- Keeps only movies rated by at least 5 neighbours, so one-off ratings don't dominate
- Handles invalid input, unknown user IDs and users with no similar neighbours
- Plots a Seaborn heatmap of similarity between users
- Reusable `recommend()` function that can be imported into other code

## How it works

1. Load `ratings.csv` and `movies.csv`.
2. Pivot the ratings into a table with one row per user and one column per movie.
3. Subtract each user's average rating and fill unrated movies with 0.
4. Normalise each user's vector and compute all similarities with a single matrix multiplication.
5. For a given user, take the `k=30` most similar users with positive similarity.
6. Predicted rating = the user's average + the similarity-weighted opinion of those neighbours.
7. Return the top `n=10` unseen movies, with their predicted score and number of neighbour votes.

## Tech stack

Python, NumPy, Pandas, Matplotlib, Seaborn

## Dataset

[MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/): about 100,000 ratings from 600+ users on 9,000+ movies.
Download it, unzip it and place `ratings.csv` and `movies.csv` in the project folder. The data files are not included in this repository.

## Run it

```bash
git clone https://github.com/Ashwanisinghchouhan1/Movie-recommender.git
cd Movie-recommender
pip install -r requirements.txt
python movie_recommender.py
```

Enter a user ID when prompted (for example `1`).

## Use as a function

```python
from movie_recommender import recommend

recommend(user_id=1, n=5, k=30, min_votes=5)
```

Parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `n` | 10 | number of movies to return |
| `k` | 30 | number of similar users to consider |
| `min_votes` | 5 | minimum neighbour ratings needed for a movie to be recommended |

## Example output

```
Enter user id: 1
            title  score  votes
  <movie title 1>   4.9     12
  <movie title 2>   4.8      9
  ...
```

Add your heatmap screenshot here:

![User similarity heatmap](images/heatmap.png)

## Limitations and future work

- **Cold start:** new users with no ratings get no personalised results. Fallback idea: recommend popular movies.
- Uses ratings only and ignores genres.
- The dense similarity matrix will not scale to MovieLens 32M. Sparse matrices (SciPy) would help.
- No evaluation yet. Planned: RMSE on a held-out test set.
- Planned: item-based filtering and a "movies similar to X" search.

## Dataset credit

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4, Article 19. https://doi.org/10.1145/2827872
