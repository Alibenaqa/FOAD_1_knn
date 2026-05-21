class BaseMLModel:
	"""
	Classe de base pour les modèles ML vanilla.

	Fournit evaluate (cross-validation stratifiée + F1-weighted) et
	grid_search (recherche exhaustive sur un param_grid) afin de
	respecter le principe DRY : KNN et DecisionTree héritent de cette
	classe sans dupliquer ces mécanismes.

	Les sous-classes doivent implémenter :
	  - fit(X, y)
	  - predict(X)  -> list
	  - _get_params() -> dict
	"""

	# ------------------------------------------------------------------ #
	#  Interface à implémenter par les sous-classes                        #
	# ------------------------------------------------------------------ #

	def fit(self, X, y):
		raise NotImplementedError

	def predict(self, X):
		raise NotImplementedError

	def _get_params(self):
		raise NotImplementedError

	def _set_params(self, params):
		for key, val in params.items():
			setattr(self, key, val)

	# ------------------------------------------------------------------ #
	#  Métriques                                                           #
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

	# ------------------------------------------------------------------ #
	#  Cross-validation stratifiée                                         #
	# ------------------------------------------------------------------ #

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
		"""Validation croisée stratifiée — retourne la liste des scores par fold."""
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

		print(f"Params : {self._get_params()}")
		print(f"{scoring} moyen : {mean_score:.4f} +/- {std_score:.4f}")
		print("-" * 20)
		return scores

	# ------------------------------------------------------------------ #
	#  Grid Search générique (produit cartésien du param_grid)             #
	# ------------------------------------------------------------------ #

	def _cartesian_product(self, param_grid):
		"""Produit cartésien d'un dict {param: [valeurs]} — sans import itertools."""
		keys   = list(param_grid.keys())
		combos = [{}]
		for key in keys:
			new_combos = []
			for combo in combos:
				for val in param_grid[key]:
					new_combo        = dict(combo)
					new_combo[key]   = val
					new_combos.append(new_combo)
			combos = new_combos
		return combos

	def grid_search(self, X, y, param_grid, n_splits=10, scoring="f1_weighted"):
		"""Recherche exhaustive sur param_grid, retourne (best_params, best_score)."""
		best_score  = -float("inf")
		best_params = None

		for params in self._cartesian_product(param_grid):
			self._set_params(params)
			scores     = self.evaluate(X, y, n_splits=n_splits, scoring=scoring)
			mean_score = sum(scores) / len(scores)

			if mean_score > best_score:
				best_score  = mean_score
				best_params = dict(params)

		self._set_params(best_params)
		print("=" * 100)
		print(f"Optimal params : {best_params}  |  {scoring} : {best_score:.4f}")
		print("=" * 100)
		return best_params, best_score
