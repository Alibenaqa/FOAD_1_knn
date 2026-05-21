from data_loader import load_normalized_data
from base_ml_model import BaseMLModel


class KNN(BaseMLModel):
	def __init__(self, n_neighbors=5):
		self.n_neighbors = n_neighbors
		self.X_train     = None
		self.y_train     = None

	def _get_params(self):
		return {"n_neighbors": self.n_neighbors}

	# ------------------------------------------------------------------ #
	#  Fit                                                                 #
	# ------------------------------------------------------------------ #

	def fit(self, X, y):
		self.X_train = [list(x) for x in X]
		self.y_train = list(y)

	# ------------------------------------------------------------------ #
	#  Predict                                                             #
	# ------------------------------------------------------------------ #

	def _euclidean_distance(self, x1, x2):
		return sum((a - b) ** 2 for a, b in zip(x1, x2)) ** 0.5

	def _predict_one(self, x):
		distances = sorted(
			[(self._euclidean_distance(x, x_train), label)
			 for x_train, label in zip(self.X_train, self.y_train)],
			key=lambda t: t[0],
		)
		k_labels = [label for _, label in distances[:self.n_neighbors]]
		counts   = {}
		for label in k_labels:
			counts[label] = counts.get(label, 0) + 1
		return max(counts, key=counts.get)

	def predict(self, X):
		return [self._predict_one(list(x)) for x in X]

	# ------------------------------------------------------------------ #
	#  Grid Search — surcharge pour param_grid par défaut KNN-specific     #
	# ------------------------------------------------------------------ #

	def grid_search(self, X, y, n_neighbors_range=range(1, 100, 2),
					n_splits=10, scoring="f1_weighted"):
		param_grid = {"n_neighbors": list(n_neighbors_range)}
		return super().grid_search(X, y, param_grid, n_splits, scoring)


if __name__ == "__main__":
	X_normalized, Y, _ = load_normalized_data(file_path="../bienetre.csv")

	knn = KNN(n_neighbors=5)
	best_params, best_score = knn.grid_search(
		X_normalized, Y,
		n_neighbors_range=range(1, 20, 2),
	)

	print(f"\nÉvaluation finale avec {best_params}")
	knn.evaluate(X_normalized, Y)
