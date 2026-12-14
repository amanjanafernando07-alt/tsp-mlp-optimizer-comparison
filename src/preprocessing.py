import time
import numpy as np
import pandas as pd


def load_and_normalize_matrix(filepath: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(filepath, index_col=0)
    dist_matrix = df.to_numpy(dtype=np.float64)

    assert dist_matrix.shape == (100, 100), "Expected a 100x100 distance matrix!"
    assert not np.isnan(dist_matrix).any(), "Matrix contains NaN values!"
    assert (dist_matrix >= 0).all(), "Matrix contains negative values!"
    assert np.all(np.diag(dist_matrix) == 0), "Diagonal values must be zero!"
    assert np.allclose(dist_matrix, dist_matrix.T, atol=1e-8), "Matrix must be symmetric!"

    # Min-Max normalization to [0, 1]
    norm_matrix = dist_matrix / dist_matrix.max()
    return dist_matrix, norm_matrix


def nearest_neighbor_tour(dist_mat: np.ndarray, start_city: int) -> np.ndarray:
    n = dist_mat.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour = [start_city]
    visited[start_city] = True
    curr = start_city

    for _ in range(n - 1):
        dists = np.where(visited, np.inf, dist_mat[curr])
        nxt = int(np.argmin(dists))
        tour.append(nxt)
        visited[nxt] = True
        curr = nxt

    return np.array(tour, dtype=np.int64)


def two_opt(dist_mat: np.ndarray, tour: np.ndarray) -> np.ndarray:
    n = len(tour)
    best_tour = tour.copy()
    improved = True

    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n):
                if j - i == 1:
                    continue
                a, b = best_tour[i - 1], best_tour[i]
                c, d = best_tour[j], best_tour[(j + 1) % n]
                if dist_mat[a, c] + dist_mat[b, d] < dist_mat[a, b] + dist_mat[c, d] - 1e-9:
                    best_tour[i:j + 1] = best_tour[i:j + 1][::-1]
                    improved = True

    return best_tour


def tour_length(dist_mat: np.ndarray, tour: np.ndarray) -> float:
    return float(np.sum(dist_mat[tour, np.roll(tour, -1)]))


def extract_features_from_tours(tour_list: list[np.ndarray], norm_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = norm_mat.shape[0]
    X_list, y_list = [], []

    for tour in tour_list:
        visited = np.zeros(n, dtype=np.float64)
        for step in range(n - 1):
            curr_city = tour[step]
            next_city = tour[step + 1]
            visited[curr_city] = 1.0
            # Feature vector (200): 100 normalized distances from current city + 100 visited mask flags
            features = np.concatenate([norm_mat[curr_city], visited])
            X_list.append(features)
            y_list.append(next_city)

    return np.array(X_list, dtype=np.float64), np.array(y_list, dtype=np.int64)


def prepare_tsp_dataset(
    csv_path: str = "tsp_data_100_distance_matrix.csv",
    save_path: str = "tsp_preprocessed.npz",
    seed: int = 42,
) -> dict[str, np.ndarray]:
    t0 = time.time()
    dist_matrix, norm_matrix = load_and_normalize_matrix(csv_path)
    n_cities = dist_matrix.shape[0]

    # Generate 100 reference tours (one from each starting city) refined with 2-opt
    tours = []
    nn_lengths, opt_lengths = [], []
    for start in range(n_cities):
        nn_t = nearest_neighbor_tour(dist_matrix, start)
        opt_t = two_opt(dist_matrix, nn_t)
        tours.append(opt_t)
        nn_lengths.append(tour_length(dist_matrix, nn_t))
        opt_lengths.append(tour_length(dist_matrix, opt_t))

    # Split at the tour level (70 Train / 15 Val / 15 Test) to prevent data leakage
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tours))
    train_tours = [tours[i] for i in perm[:70]]
    val_tours = [tours[i] for i in perm[70:85]]
    test_tours = [tours[i] for i in perm[85:]]

    X_train, y_train = extract_features_from_tours(train_tours, norm_matrix)
    X_val, y_val = extract_features_from_tours(val_tours, norm_matrix)
    X_test, y_test = extract_features_from_tours(test_tours, norm_matrix)

    np.savez(
        save_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        norm_matrix=norm_matrix,
        dist_matrix=dist_matrix,
    )

    elapsed = time.time() - t0
    print(f"Preprocessing completed in {elapsed:.2f}s")
    print(f"NN Mean Tour Length: {np.mean(nn_lengths):.2f} -> 2-Opt Mean Tour Length: {np.mean(opt_lengths):.2f} (Best: {np.min(opt_lengths):.2f})")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    print(f"X_test:  {X_test.shape}, y_test:  {y_test.shape}")
    print(f"Saved dataset to '{save_path}'")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "norm_matrix": norm_matrix, "dist_matrix": dist_matrix,
    }


if __name__ == "__main__":
    prepare_tsp_dataset()
