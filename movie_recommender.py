import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load data (keep both CSV files in the same folder as this script)
ratings = pd.read_csv("ratings.csv")   # userId, movieId, rating, timestamp
movies = pd.read_csv("movies.csv")     # movieId, title, genres

# 2. User x Movie table (NaN means not rated)
table = ratings.pivot_table(index="userId", columns="movieId", values="rating")

# 3. Subtract each user's average, so strict and generous raters compare fairly
user_mean = table.mean(axis=1)
centered = table.sub(user_mean, axis=0).fillna(0).to_numpy()

# 4. Cosine similarity between all users (mean-centered = Pearson correlation)
norms = np.linalg.norm(centered, axis=1, keepdims=True)
norms[norms == 0] = 1                  # avoid divide by zero
unit = centered / norms
similarity = unit @ unit.T
np.fill_diagonal(similarity, 0)        # ignore self-similarity


# 5. Recommend movies
def recommend(user_id, n=10, k=30, min_votes=5):
    if user_id not in table.index:
        return pd.DataFrame(columns=["movieId", "title", "score", "votes"])

    u = table.index.get_loc(user_id)
    top = np.argsort(similarity[u])[::-1][:k]    # k most similar users
    top = top[similarity[u, top] > 0]

    # Handle case where user has no positively correlated neighbors
    if len(top) == 0:
        return pd.DataFrame(columns=["movieId", "title", "score", "votes"])

    weights = similarity[u, top]
    rated = table.iloc[top].notna().to_numpy()
    votes = rated.sum(axis=0)
    weight_sum = weights @ rated
    weight_sum[weight_sum == 0] = 1

    # Predicted rating = user's average + weighted opinion of neighbors
    scores = user_mean.iloc[u] + (weights @ centered[top]) / weight_sum
    scores = np.clip(scores, 0.5, 5.0)           # keep within MovieLens scale

    result = pd.DataFrame({"movieId": table.columns, "score": scores, "votes": votes})
    unseen = table.iloc[u].isna().to_numpy()
    result = result[unseen & (result["votes"] >= min_votes)]
    result = result.sort_values("score", ascending=False).head(n)
    return result.merge(movies[["movieId", "title"]], on="movieId")


if __name__ == "__main__":
    # 6. Try it
    try:
        user = int(input("Enter user id: "))
    except ValueError:
        print("Invalid input. Please enter a numeric user ID.")
    else:
        if user in table.index:
            recs = recommend(user)
            if recs.empty:
                print("No recommendations found for this user.")
            else:
                print(recs[["title", "score", "votes"]].to_string(index=False))
        else:
            print("User not found")

    # 7. Heatmap of the first 20 users
    sns.heatmap(
        similarity[:20, :20],
        cmap="coolwarm",
        center=0,
        xticklabels=table.index[:20],
        yticklabels=table.index[:20],
    )
    plt.title("User similarity")
    plt.show()
