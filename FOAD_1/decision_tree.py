import math
from data_loader import load_normalized_data


class _Node:
	def __init__(self):
		self.feature_idx = None
		self.threshold   = None
		self.left        = None
		self.right       = None
		self.label       = None  # non-None uniquement pour les feuilles


class DecisionTree:
	def __init__(self, max_depth=None, min_samples_split=2, criterion="gini"):
		self.max_depth         = max_depth
		self.min_samples_split = min_samples_split
		self.criterion         = criterion
		self.root              = None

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
		n         = len(X)
		n_features = len(X[0])
		parent_counts    = self._count_labels(y)
		parent_impurity  = self._impurity_from_counts(parent_counts, n)

		best_gain   = -float("inf")
		best_feat   = None
		best_thresh = None

		for feat_idx in range(n_features):
			sorted_idx = sorted(range(n), key=lambda i: X[i][feat_idx])

			left_counts  = {}
			right_counts = dict(parent_counts)

			for k in range(n - 1):
				lbl = y[sorted_idx[k]]
				left_counts[lbl]  = left_counts.get(lbl, 0) + 1
				right_counts[lbl] -= 1
				if right_counts[lbl] == 0:
					del right_counts[lbl]

				# Pas de split si valeur identique au suivant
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
	#  Construction récursive de l'arbre                                   #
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
	#  Fit                                                                 #
	# ------------------------------------------------------------------ #

	def fit(self, X, y):
		self.root = self._build_tree([list(x) for x in X], list(y), depth=0)

	# ------------------------------------------------------------------ #
	#  Predict                                                             #
	# ------------------------------------------------------------------ #

	def _predict_one(self, x, node):
		if node.label is not None:
			return node.label
		if x[node.feature_idx] <= node.threshold:
			return self._predict_one(x, node.left)
		return self._predict_one(x, node.right)

	def predict(self, X):
		return [self._predict_one(list(x), self.root) for x in X]

	# ------------------------------------------------------------------ #
	#  Evaluate — cross-validation stratifiée + F1-weighted               #
	# ------------------------------------------------------------------ #

	def _f1_weighted(self, y_true, y_pred):
		classes = list(set(y_true))
		total   = len(y_true)
		score   = 0.0
		for c in classes:
			tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
			fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
			fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
			precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
			recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
			f1 = (2 * precision * recall / (precision + recall)
				  if (precision + recall) > 0 else 0.0)
			support = sum(1 for yt in y_true if yt == c)
			score  += f1 * support / total
		return score

	def _stratified_kfold_indices(self, y, n_splits):
		class_indices = {}
		for i, label in enumerate(y):
			if label not in class_indices:
				class_indices[label] = []
			class_indices[label].append(i)

		folds = [[] for _ in range(n_splits)]
		for indices in class_indices.values():
			chunk_size = len(indices) // n_splits
			remainder  = len(indices) % n_splits
			start = 0
			for fold_idx in range(n_splits):
				end = start + chunk_size + (1 if fold_idx < remainder else 0)
				folds[fold_idx].extend(indices[start:end])
				start = end
		return folds

	def evaluate(self, X, y, n_splits=10, scoring="f1_weighted"):
		X_list = [list(x) for x in X]
		y_list = list(y)
		folds  = self._stratified_kfold_indices(y_list, n_splits)
		scores = []

		for fold_idx in range(n_splits):
			test_set  = set(folds[fold_idx])
			train_idx = [i for i in range(len(X_list)) if i not in test_set]
			test_idx  = list(test_set)

			X_train = [X_list[i] for i in train_idx]
			y_train = [y_list[i] for i in train_idx]
			X_test  = [X_list[i] for i in test_idx]
			y_test  = [y_list[i] for i in test_idx]

			self.fit(X_train, y_train)
			y_pred = self.predict(X_test)
			scores.append(self._f1_weighted(y_test, y_pred))

		mean_score = sum(scores) / len(scores)
		std_score  = (sum((s - mean_score) ** 2 for s in scores) / len(scores)) ** 0.5

		print(f"max_depth={self.max_depth} | min_samples_split={self.min_samples_split} | criterion={self.criterion}")
		print(f"{scoring} moyen : {mean_score:.4f} +/- {std_score:.4f}")
		print("-" * 20)
		return scores

	# ------------------------------------------------------------------ #
	#  Grid Search                                                         #
	# ------------------------------------------------------------------ #

	def grid_search(
		self, X, y,
		max_depth_options=None,
		min_samples_split_options=None,
		criterion_options=None,
		n_splits=10,
		scoring="f1_weighted",
	):
		max_depth_options         = max_depth_options         or [None, 3, 5, 10]
		min_samples_split_options = min_samples_split_options or [2, 5, 10]
		criterion_options         = criterion_options         or ["gini", "entropy"]

		best_score  = -float("inf")
		best_params = None

		for criterion in criterion_options:
			for max_depth in max_depth_options:
				for min_samples_split in min_samples_split_options:
					self.criterion         = criterion
					self.max_depth         = max_depth
					self.min_samples_split = min_samples_split

					scores     = self.evaluate(X, y, n_splits=n_splits, scoring=scoring)
					mean_score = sum(scores) / len(scores)

					if mean_score > best_score:
						best_score  = mean_score
						best_params = {
							"criterion":         criterion,
							"max_depth":         max_depth,
							"min_samples_split": min_samples_split,
						}

		# Restaurer les meilleurs paramètres
		self.criterion         = best_params["criterion"]
		self.max_depth         = best_params["max_depth"]
		self.min_samples_split = best_params["min_samples_split"]

		print("=" * 100)
		print(f"Optimal params : {best_params}  |  {scoring} : {best_score:.4f}")
		print("=" * 100)
		return best_params, best_score


if __name__ == "__main__":
	X_normalized, Y, _ = load_normalized_data(file_path="../bienetre.csv")

	dt = DecisionTree()
	best_params, best_score = dt.grid_search(
		X_normalized, Y,
		max_depth_options=[3, 5, 10],
		n_splits=5,
	)
	print(f"\nÉvaluation finale avec {best_params}")
	dt.evaluate(X_normalized, Y, n_splits=5)
