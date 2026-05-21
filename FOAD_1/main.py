from data_loader import load_normalized_data
from knn import KNN
from decision_tree import DecisionTree

if __name__ == "__main__":
	X_normalized, Y, _ = load_normalized_data(file_path="../bienetre.csv")

	print("=" * 40, "KNN", "=" * 40)
	knn = KNN(n_neighbors=5)
	best_k, best_score = knn.grid_search(
		X_normalized, Y,
		n_neighbors_range=range(1, 20, 2),
	)

	print("\n" + "=" * 40 + " Decision Tree " + "=" * 40)
	dt = DecisionTree()
	best_params, best_score = dt.grid_search(
		X_normalized, Y,
		max_depth_options=[3, 5, 10],
		n_splits=5,
	)
