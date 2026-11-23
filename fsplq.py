from quapy.method.base import BaseQuantifier
from sklearn.base import clone
import numpy as np
from scipy import sparse
 
class FewShotPseudoLabeling(BaseQuantifier):
    """
    Few-shot quantification model using pseudo-labeling.
    
    This model:
    1. Fits a classifier using the few-shot training examples
     2. At prediction time, uses the classifier to identify up to n pseudo-labeled
         examples per class from the test set (using a pseudo-labeling strategy)
         and then enforces the minimum class support required by the downstream
         quantifier
    3. Trains a new classifier on the extended training set (few-shots + pseudo-labeled)
    4. Performs quantification using the specified quantification model
    
    Parameters
    ----------
    base_classifier : sklearn classifier
        The classifier to use for initial predictions and final quantification
    quantifier : quapy quantifier
        The quantification model to use (e.g., CC, ACC, PCC, etc.)
    sampling : str
        Pseudo-labeling strategy: 'MC' (maximum confidence), 'RS' (random
        sampling), 'CS' (confidence sampling), or 'CT' (confidence threshold)
    n_pseudo_labels : int
        Number of examples to automatically label per class (MC, RS, CS)
    confidence_threshold : float, optional
        Minimum probability of the predicted class for sampling='CT'
    max_pseudo_labels_per_class : int, optional
        Optional maximum number of pseudo-labels per class for sampling='CT'
    """
    
    def __init__(
        self,
        base_classifier,
        quantifier,
        sampling,
        n_pseudo_labels,
        confidence_threshold=None,
        max_pseudo_labels_per_class=None,
    ):
        self.base_classifier = base_classifier
        self.quantifier = quantifier
        self.sampling = sampling
        self.n_pseudo_labels = n_pseudo_labels
        self.confidence_threshold = confidence_threshold
        self.max_pseudo_labels_per_class = max_pseudo_labels_per_class
        self.initial_classifier = None
        self.min_required = max(n_pseudo_labels // 100, 1)

    def _required_examples_per_class(self):
        val_split = getattr(self.quantifier, 'val_split', None)
        if isinstance(val_split, int):
            return max(val_split, 2)
        if isinstance(val_split, float):
            return 2
        return max(self.min_required, 2)

    def _compute_class_scores(self, X):
        if hasattr(self.initial_classifier, 'predict_proba'):
            return self.initial_classifier.predict_proba(X)
        if hasattr(self.initial_classifier, 'decision_function'):
            decision = self.initial_classifier.decision_function(X)
            if len(self.classes_) == 2:
                decision = np.asarray(decision).ravel()
                return np.column_stack([-decision, decision])
            return np.asarray(decision)
        raise ValueError("Classifier must have either predict_proba or decision_function method")

    def _has_required_support(self, pseudo_labels):
        required = self._required_examples_per_class()
        if required <= 1:
            return True

        if len(pseudo_labels) > 0:
            labels = np.concatenate([np.asarray(self.y_train), np.asarray(pseudo_labels)])
        else:
            labels = np.asarray(self.y_train)
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        counts = {label: int(cnt) for label, cnt in zip(unique_labels, label_counts)}
        return all(counts.get(label, 0) >= required for label in self.classes_)

    @staticmethod
    def _top_k_indices(scores, k):
        n = int(scores.shape[0])
        k = int(k)
        if k <= 0 or n == 0:
            return np.empty(0, dtype=int)
        if k >= n:
            return np.arange(n, dtype=int)
        return np.argpartition(scores, -k)[-k:]

    def _confidence_threshold_selection(self, probas):
        probas = np.asarray(probas, dtype=float)
        winners = np.argmax(probas, axis=1)
        winning_scores = probas[np.arange(probas.shape[0]), winners]
        exact_ties = np.sum(probas == winning_scores[:, None], axis=1) > 1
        eligible = (~exact_ties) & (
            winning_scores >= float(self.confidence_threshold)
        )

        selected_indices = []
        selected_labels = []
        cap = self.max_pseudo_labels_per_class
        cap = None if cap is None else int(cap)
        for class_idx, class_label in enumerate(self.classes_):
            indices = np.flatnonzero(eligible & (winners == class_idx))
            if cap is not None and indices.size > cap:
                order = np.lexsort((indices, -winning_scores[indices]))
                indices = indices[order[:cap]]
            selected_indices.extend(indices.tolist())
            selected_labels.extend([class_label] * int(indices.size))

        if selected_indices:
            order = np.argsort(np.asarray(selected_indices), kind='stable')
            selected_indices = np.asarray(selected_indices, dtype=int)[order].tolist()
            selected_labels = np.asarray(selected_labels)[order].tolist()
        return selected_indices, selected_labels

    def _dedupe_pseudo_labels(self, probas, pseudo_labeled_indices, pseudo_labels):
        if len(pseudo_labeled_indices) <= 1:
            return pseudo_labeled_indices, pseudo_labels

        indices = np.asarray(pseudo_labeled_indices, dtype=int)
        labels = np.asarray(pseudo_labels)

        label_to_class_idx = {label: idx for idx, label in enumerate(self.classes_)}
        class_indices = np.fromiter(
            (label_to_class_idx[label] for label in labels),
            dtype=int,
            count=labels.size,
        )
        scores = probas[indices, class_indices]

        order = np.lexsort((-scores, indices))
        sorted_indices = indices[order]
        sorted_labels = labels[order]
        first_in_group = np.r_[True, sorted_indices[1:] != sorted_indices[:-1]]

        return sorted_indices[first_in_group].tolist(), sorted_labels[first_in_group].tolist()

    def _ensure_min_class_support(self, probas, pseudo_labeled_indices, pseudo_labels):
        required = self._required_examples_per_class()
        if required <= 1:
            return pseudo_labeled_indices, pseudo_labels

        if len(pseudo_labels) > 0:
            base_labels = np.concatenate([np.asarray(self.y_train), np.asarray(pseudo_labels)])
        else:
            base_labels = np.asarray(self.y_train)

        counts = {label: 0 for label in self.classes_}
        unique_labels, label_counts = np.unique(base_labels, return_counts=True)
        counts.update({label: int(cnt) for label, cnt in zip(unique_labels, label_counts)})

        n_samples = int(probas.shape[0])
        selected_mask = np.zeros(n_samples, dtype=bool)
        if len(pseudo_labeled_indices) > 0:
            selected_mask[np.asarray(pseudo_labeled_indices, dtype=int)] = True

        for class_idx, class_label in enumerate(self.classes_):
            missing = required - counts[class_label]
            if missing <= 0:
                continue

            available = np.flatnonzero(~selected_mask)
            if available.size > 0:
                take = min(int(missing), int(available.size))
                top_local = self._top_k_indices(probas[available, class_idx], take)
                chosen = available[top_local]
                pseudo_labeled_indices.extend(chosen.tolist())
                pseudo_labels.extend([class_label] * int(chosen.size))
                selected_mask[chosen] = True
                counts[class_label] += int(chosen.size)
                missing -= int(chosen.size)

            if missing > 0:
                dup = self._top_k_indices(probas[:, class_idx], int(missing))
                pseudo_labeled_indices.extend(dup.tolist())
                pseudo_labels.extend([class_label] * int(dup.size))
                counts[class_label] += int(dup.size)

        return pseudo_labeled_indices, pseudo_labels
        
    def fit(self, X, y):
        if self.sampling == 'CT' and self.confidence_threshold is None:
            raise ValueError("sampling='CT' requires confidence_threshold")
        self.initial_classifier = clone(self.base_classifier)
        self.initial_classifier.fit(X, y)
        
        self.X_train = X
        self.y_train = y
        self.classes_ = np.unique(y)
        
        return self
        
    def predict(self, X):
        pseudo_labeled_indices = []
        pseudo_labels = []
        probas = None
        
        if self.sampling=='MC':
            probas = self._compute_class_scores(X)
            n_samples = int(probas.shape[0])
            for class_idx, class_label in enumerate(self.classes_):

                class_scores = probas[:, class_idx]

                top_n_indices = self._top_k_indices(class_scores, self.n_pseudo_labels)
                
                pseudo_labeled_indices.extend(top_n_indices.tolist())
                pseudo_labels.extend([class_label] * len(top_n_indices))
        elif self.sampling == 'CT':
            probas = self.initial_classifier.predict_proba(X)
            pseudo_labeled_indices, pseudo_labels = self._confidence_threshold_selection(probas)
        elif self.sampling=='RS':
            predictions = self.initial_classifier.predict(X)

            for class_label in self.classes_:
                class_mask = predictions == class_label
                class_indices = np.flatnonzero(class_mask)
                
                if len(class_indices) < self.n_pseudo_labels:
                    pseudo_labeled_indices.extend(class_indices.tolist())
                    pseudo_labels.extend([class_label] * len(class_indices))
                else:
                    top_n_indices = np.random.choice(class_indices, self.n_pseudo_labels, replace=False)
                
                    pseudo_labeled_indices.extend(top_n_indices.tolist())
                    pseudo_labels.extend([class_label] * len(top_n_indices))
        elif self.sampling=='CS':
            probas = self._compute_class_scores(X)
            n_samples = int(probas.shape[0])

            indices = np.arange(n_samples, dtype=int)

            for class_idx, class_label in enumerate(self.classes_):
                class_scores = probas[:, class_idx]

                normalized_scores = np.exp(class_scores - np.max(class_scores))
                normalized_scores = normalized_scores / (normalized_scores.sum() + 1e-10)

                selected = np.random.choice(
                    indices, 
                    size=min(self.n_pseudo_labels, n_samples), 
                    replace=False, 
                    p=normalized_scores
                )
                pseudo_labeled_indices.extend(selected.tolist())
                pseudo_labels.extend([class_label] * len(selected))
        else:
            raise ValueError(f"Unknown sampling strategy {self.sampling}")

        if probas is not None:
            pseudo_labeled_indices, pseudo_labels = self._dedupe_pseudo_labels(
                probas,
                pseudo_labeled_indices,
                pseudo_labels,
            )

        if self.sampling != 'CT' and not self._has_required_support(pseudo_labels):
            if probas is None:
                probas = self._compute_class_scores(X)
            pseudo_labeled_indices, pseudo_labels = self._ensure_min_class_support(
                probas,
                pseudo_labeled_indices,
                pseudo_labels,
            )

        pseudo_labeled_indices = np.asarray(pseudo_labeled_indices, dtype=int)
        pseudo_labels = np.asarray(pseudo_labels)
        
        if sparse.issparse(self.X_train):
            X_extended = sparse.vstack([self.X_train, X[pseudo_labeled_indices]])
        else:
            X_extended = np.vstack([self.X_train, X[pseudo_labeled_indices]])
        y_extended = np.concatenate([self.y_train, pseudo_labels])
        
        quantifier_instance = clone(self.quantifier)
        quantifier_instance.fit(X_extended, y_extended)
        
        prevalence = quantifier_instance.quantify(X)
        
        return prevalence
