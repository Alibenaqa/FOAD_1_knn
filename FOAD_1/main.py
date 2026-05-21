from data_loader import load_normalized_data
from knn import KNN

if __name__ == "__main__":
	X_normalized, Y, _ = load_normalized_data(file_path="../bienetre.csv")

	knn = KNN(n_neighbors=5)

	best_k, best_score = knn.grid_search(
		X_normalized, Y,
		n_neighbors_range=range(1, 100, 2),
	)

	print(f"\nÉvaluation finale avec k={best_k}")
	knn.evaluate(X_normalized, Y)
