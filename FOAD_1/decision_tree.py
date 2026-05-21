import math
from data_loader import load_normalized_data
from base_ml_model import BaseMLModel


class _Node:
	def __init__(self):
		self.feature_idx = None
		self.threshold   = None
		self.left        = None
		self.right       = None
		self.label       = None  # non-None uniquement pour les feuilles


class DecisionTree(BaseMLModel):
	def __init__(self, max_depth=None, min_samples_split=2, criterion="gini"):
		self.max_depth         = max_depth
		self.min_samples_split = min_samples_split
		self.criterion         = criterion
		self.root              = None

	def _get_params(self):
		return {
			"criterion":         self.criterion,
			"max_depth":         self.max_depth,
			"min_samples_split": self.min_samples_split,
		}

	# ------------------------------------------------------------------ #
	#  Métriques d'impureté                                                #
	# ------------------------------------------------------------------ #

	def _count_labels(self, y):
		counts = {}
		for lbl in y:
			counts[lbl] = counts.get(lbl, 0) + 1
		return counts

	def _gini_from_counts(self, counts, n):
		if n == 0:
			return 0.0
		return 1.0 - sum((c / n) ** 2 for c in counts.values())

	def _entropy_from_counts(self, counts, n):
		if n == 0:
			return 0.0
		result = 0.0
		for c in counts.values():
			p = c / n
			if p > 0:
				result -= p * math.log2(p)
		return result

	def _impurity_from_counts(self, counts, n):
		if self.criterion == "gini":
			return self._gini_from_counts(counts, n)
		return self._entropy_from_counts(counts, n)

	# ------------------------------------------------------------------ #
	#  Recherche du meilleur split — O(p · n·log n)                        #
	# ------------------------------------------------------------------ #

	def _best_split(self, X, y):
		n              = len(X)
		n_features     = len(X[0])
		parent_counts  = self._count_labels(y)
		parent_impurity = self._impurity_from_counts(parent_counts, n)

		best_gain   = -float("inf")
		best_feat   = None
		best_thresh = None

		for feat_idx in range(n_features):
			sorted_idx   = sorted(range(n), key=lambda i: X[i][feat_idx])
			left_counts  = {}
			right_counts = dict(parent_counts)

			for k in range(n - 1):
				lbl = y[sorted_idx[k]]
				left_counts[lbl]  = left_counts.get(lbl, 0) + 1
				right_counts[lbl] -= 1
				if right_counts[lbl] == 0:
					del right_counts[lbl]

				if X[sorted_idx[k]][feat_idx] == X[sorted_idx[k + 1]][feat_idx]:
					continue

				n_left  = k + 1
				n_right = n - n_left

				gain = parent_impurity - (
					n_left  / n * self._impurity_from_counts(left_counts,  n_left)  +
					n_right / n * self._impurity_from_counts(right_counts, n_right)
				)

				if gain > best_gain:
					best_gain   = gain
					best_feat   = feat_idx
					best_thresh = (
						X[sorted_idx[k]][feat_idx] +
						X[sorted_idx[k + 1]][feat_idx]
					) / 2

		return best_feat, best_thresh

	# ------------------------------------------------------------------ #
	#  Construction récursive                                              #
	# ------------------------------------------------------------------ #

	def _majority_label(self, y):
		counts = self._count_labels(y)
		return max(counts, key=counts.get)

	def _build_tree(self, X, y, depth):
		node = _Node()

		if (
			len(set(y)) == 1
			or len(y) < self.min_samples_split
			or (self.max_depth is not None and depth >= self.max_depth)
		):
			node.label = self._majority_label(y)
			return node

		feat_idx, threshold = self._best_split(X, y)

		if feat_idx is None:
			node.label = self._majority_label(y)
			return node

		left_idx  = [i for i in range(len(X)) if X[i][feat_idx] <= threshold]
		right_idx = [i for i in range(len(X)) if X[i][feat_idx] >  threshold]

		node.feature_idx = feat_idx
		node.threshold   = threshold
		node.left  = self._build_tree(
			[X[i] for i in left_idx],  [y[i] for i in left_idx],  depth + 1
		)
		node.right = self._build_tree(
			[X[i] for i in right_idx], [y[i] for i in right_idx], depth + 1
		)
		return node

	# ------------------------------------------------------------------ #
	#  Fit / Predict                                                       #
	# ------------------------------------------------------------------ #

	def fit(self, X, y):
		self.root = self._build_tree([list(x) for x in X], list(y), depth=0)

	def _predict_one(self, x, node):
		if node.label is not None:
			return node.label
		if x[node.feature_idx] <= node.threshold:
			return self._predict_one(x, node.left)
		return self._predict_one(x, node.right)

	def predict(self, X):
		return [self._predict_one(list(x), self.root) for x in X]

	# ------------------------------------------------------------------ #
	#  Grid Search — surcharge pour param_grid par défaut DT-specific      #
	# ------------------------------------------------------------------ #

	def grid_search(
		self, X, y,
		param_grid=None,
		n_splits=10,
		scoring="f1_weighted",
	):
		if param_grid is None:
			param_grid = {
				"criterion":         ["gini", "entropy"],
				"max_depth":         [None, 3, 5, 10],
				"min_samples_split": [2, 5, 10],
			}
		return super().grid_search(X, y, param_grid, n_splits, scoring)


if __name__ == "__main__":
	X_normalized, Y, _ = load_normalized_data(file_path="../bienetre.csv")

	dt = DecisionTree()
	best_params, best_score = dt.grid_search(
		X_normalized, Y,
		param_grid={
			"criterion":         ["gini"],
			"max_depth":         [3, 5, 10],
			"min_samples_split": [2, 5],
		},
		n_splits=5,
	)
	print(f"\nÉvaluation finale avec {best_params}")
	dt.evaluate(X_normalized, Y, n_splits=5)
