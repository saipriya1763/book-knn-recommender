from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def build_recommender(df_books, df_ratings):
    user_counts = df_ratings["user"].value_counts()
    book_counts = df_ratings["isbn"].value_counts()

    df_filtered = df_ratings[
        df_ratings["user"].isin(user_counts[user_counts >= 200].index)
        & df_ratings["isbn"].isin(book_counts[book_counts >= 100].index)
    ].copy()

    df_merged = df_filtered.merge(
        df_books[["isbn", "title"]].drop_duplicates("isbn"),
        on="isbn",
        how="inner",
    ).drop_duplicates(["user", "title"])

    matrix = df_merged.pivot(index="title", columns="user", values="rating").fillna(0)
    model = NearestNeighbors(metric="cosine", algorithm="brute")
    model.fit(csr_matrix(matrix.values))

    def get_recommends(book=""):
        if book not in matrix.index:
            return [book, []]
        idx = matrix.index.get_loc(book)
        distances, indices = model.kneighbors(
            matrix.iloc[idx, :].values.reshape(1, -1),
            n_neighbors=6,
        )
        recs = [
            [matrix.index[i], float(d)]
            for i, d in zip(indices[0][1:], distances[0][1:])
        ]
        return [book, recs[::-1]]

    return get_recommends
