import numpy as np
from collections import Counter

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTree:
    def __init__(self, min_samples_split=2, max_depth=100, n_features=None):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
        self.root = None

    def fit(self, X, y):
        self.n_features = X.shape[1] if not self.n_features else min(X.shape[1], self.n_features)
        self.root = self.grow_tree(X, y)

    def grow_tree(self, X, y, depth=0):
        num_samples, num_features = X.shape
        num_labels = len(np.unique(y))

        # Stopping criteria
        if depth >= self.max_depth or num_labels == 1 or num_samples <= self.min_samples_split:
            leaf_value = self.most_common_label(y)
            return Node(value=leaf_value)

        # Find the best split
        feature_indices = np.random.choice(num_features, self.n_features, replace=False)
        best_feature, best_threshold = self.best_split(X, y, feature_indices)

        # If no split is found, create a leaf node
        if best_feature is None:
            leaf_value = self.most_common_label(y)
            return Node(value=leaf_value)

        # Split the dataset
        left_indices = X[:, best_feature] <= best_threshold
        right_indices = X[:, best_feature] > best_threshold
        left_child = self.grow_tree(X[left_indices], y[left_indices], depth + 1)
        right_child = self.grow_tree(X[right_indices], y[right_indices], depth + 1)
        return Node(feature=best_feature, threshold=best_threshold, left=left_child, right=right_child)

    def best_split(self, X, y, feature_indices):
        best_gain = -1
        split_feature, split_threshold = None, None

        for feature in feature_indices:
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                # Calculate information gain
                gain = self.information_gain(y, X[:, feature], threshold)
                if gain > best_gain:
                    best_gain = gain
                    split_feature = feature
                    split_threshold = threshold

        return split_feature, split_threshold

    def information_gain(self, y, feature_column, threshold):
        parent_entropy = self.entropy(y)

        # Create splits
        left_indices = feature_column <= threshold
        right_indices = feature_column > threshold
        if len(y[left_indices]) == 0 or len(y[right_indices]) == 0:
            return 0

        # Weighted average entropy of children
        n = len(y)
        n_left, n_right = len(y[left_indices]), len(y[right_indices])
        left_entropy = self.entropy(y[left_indices])
        right_entropy = self.entropy(y[right_indices])
        child_entropy = (n_left / n) * left_entropy + (n_right / n) * right_entropy

        # Information gain
        return parent_entropy - child_entropy

    def entropy(self, y):
        hist = np.bincount(y)
        ps = hist / len(y)
        return -np.sum([p * np.log2(p) for p in ps if p > 0])

    def most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]

    def predict(self, X):
        return np.array([self.traverse_tree(x, self.root) for x in X])

    def traverse_tree(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self.traverse_tree(x, node.left)
        return self.traverse_tree(x, node.right)
