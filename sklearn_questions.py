"""Assignment - making a sklearn estimator and cv splitter.

The goal of this assignment is to implement by yourself:

- a scikit-learn estimator for the KNearestNeighbors for classification
  tasks and check that it is working properly.
- a scikit-learn CV splitter where the splits are based on a Pandas
  DateTimeIndex.

Detailed instructions for question 1:
The nearest neighbor classifier predicts for a point X_i the target y_k of
the training sample X_k which is the closest to X_i. We measure proximity with
the Euclidean distance. The model will be evaluated with the accuracy (average
number of samples corectly classified). You need to implement the `fit`,
`predict` and `score` methods for this class. The code you write should pass
the test we implemented. You can run the tests by calling at the root of the
repo `pytest test_sklearn_questions.py`. Note that to be fully valid, a
scikit-learn estimator needs to check that the input given to `fit` and
`predict` are correct using the `validate_data, check_is_fitted` functions
imported in this file.
You can find more information on how they should be used in the following doc:
https://scikit-learn.org/stable/developers/develop.html#rolling-your-own-estimator.
Make sure to use them to pass `test_nearest_neighbor_check_estimator`.


Detailed instructions for question 2:
The data to split should contain the index or one column in
datatime format. Then the aim is to split the data between train and test
sets when for each pair of successive months, we learn on the first and
predict of the following. For example if you have data distributed from
november 2020 to march 2021, you have have 4 splits. The first split
will allow to learn on november data and predict on december data, the
second split to learn december and predict on january etc.

We also ask you to respect the pep8 convention: https://pep8.org. This will be
enforced with `flake8`. You can check that there is no flake8 errors by
calling `flake8` at the root of the repo.

Finally, you need to write docstrings for the methods you code and for the
class. The docstring will be checked using `pydocstyle` that you can also
call at the root of the repo.

Hints
-----
- You can use the function:

from sklearn.metrics.pairwise import pairwise_distances

to compute distances between 2 sets of samples.
"""
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.base import ClassifierMixin

from sklearn.model_selection import BaseCrossValidator

from sklearn.utils.validation import check_is_fitted
from sklearn.utils.validation import validate_data
from sklearn.metrics.pairwise import pairwise_distances


class KNearestNeighbors(ClassifierMixin, BaseEstimator):
    """KNearestNeighbors classifier."""

    def __init__(self, n_neighbors=1):  # noqa: D107
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        """Fitting function.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data to train the model.
        y : ndarray, shape (n_samples,)
            Labels associated with the training data.

        Returns
        -------
        self : instance of KNearestNeighbors
            The current instance of the classifier
        """
        X, y = validate_data(self, X, y)

        # Check if y is continuous (reject continuous targets)
        if y.dtype.kind == 'f':  # float type
            n_unique = len(np.unique(y))
            if n_unique > 30 or n_unique > len(y) * 0.5:
                raise ValueError(
                    "Unknown label type: 'continuous'. "
                    "A classifier expects discrete labels, "
                    "but a continuous target was passed."
                )

        self.X_train_ = X
        self.y_train_ = y
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        """Predict function.

        Parameters
        ----------
        X : ndarray, shape (n_test_samples, n_features)
            Data to predict on.

        Returns
        -------
        y : ndarray, shape (n_test_samples,)
            Predicted class labels for each test data sample.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)

        # Compute distances between test and training samples
        distances = pairwise_distances(X, self.X_train_, metric='euclidean')

        # Find k nearest neighbors for each test sample
        n_neighbors = min(self.n_neighbors, len(self.X_train_))
        nearest_indices = np.argsort(distances, axis=1)[:, :n_neighbors]

        # Get labels of nearest neighbors
        nearest_labels = self.y_train_[nearest_indices]

        # Predict using majority vote (mode)
        if n_neighbors == 1:
            # For k=1, just return the label of the nearest neighbor
            y_pred = nearest_labels.flatten()
        else:
            # For k>1, use majority vote
            # For each sample, find the most common label among neighbors
            y_pred = np.array([
                self._majority_vote(nearest_labels[i])
                for i in range(len(X))
            ])

        return y_pred

    def _majority_vote(self, labels):
        """Find the most common label (mode).

        Parameters
        ----------
        labels : ndarray
            Array of labels.

        Returns
        -------
        label : scalar
            The most common label.
        """
        unique_vals, counts = np.unique(labels, return_counts=True)
        return unique_vals[np.argmax(counts)]

    def score(self, X, y):
        """Calculate the score of the prediction.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data to score on.
        y : ndarray, shape (n_samples,)
            target values.

        Returns
        ----------
        score : float
            Accuracy of the model computed for the (X, y) pairs.
        """
        check_is_fitted(self)
        y_pred = self.predict(X)
        return np.mean(y_pred == y)


class MonthlySplit(BaseCrossValidator):
    """CrossValidator based on monthly split.

    Split data based on the given `time_col` (or default to index). Each split
    corresponds to one month of data for the training and the next month of
    data for the test.

    Parameters
    ----------
    time_col : str, defaults to 'index'
        Column of the input DataFrame that will be used to split the data. This
        column should be of type datetime. If split is called with a DataFrame
        for which this column is not a datetime, it will raise a ValueError.
        To use the index as column just set `time_col` to `'index'`.
    """

    def __init__(self, time_col='index'):  # noqa: D107
        self.time_col = time_col

    def get_n_splits(self, X, y=None, groups=None):
        """Return the number of splitting iterations in the cross-validator.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where `n_samples` is the number of samples
            and `n_features` is the number of features.
        y : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.
        groups : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.

        Returns
        -------
        n_splits : int
            The number of splits.
        """
        # Convert to DataFrame if needed, preserving index
        if isinstance(X, pd.Series):
            X_df = X.to_frame()
            original_index = X.index
        elif isinstance(X, pd.DataFrame):
            X_df = X.copy()
            original_index = X.index
        else:
            X_df = pd.DataFrame(X)
            original_index = X_df.index

        # Extract datetime column or index
        if self.time_col == 'index':
            # Check if the index is a DatetimeIndex
            if isinstance(original_index, pd.DatetimeIndex):
                dates = original_index
            else:
                raise ValueError("Index must be datetime type")
        else:
            if self.time_col not in X_df.columns:
                raise ValueError(
                    f"Column '{self.time_col}' not found in X"
                )
            # Column must already be datetime type
            if not pd.api.types.is_datetime64_any_dtype(X_df[self.time_col]):
                raise ValueError(
                    f"Column '{self.time_col}' must be of datetime type"
                )
            dates = X_df[self.time_col]

        # Get unique year-month pairs
        # Convert to DatetimeIndex if it's a Series, then to period
        if isinstance(dates, pd.Series):
            year_month = pd.DatetimeIndex(dates).to_period('M').unique()
        else:
            year_month = dates.to_period('M').unique()
        year_month = sorted(year_month)

        # Count consecutive month pairs
        n_splits = len(year_month) - 1
        return max(0, n_splits)

    def split(self, X, y, groups=None):
        """Generate indices to split data into training and test set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where `n_samples` is the number of samples
            and `n_features` is the number of features.
        y : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.
        groups : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.

        Yields
        ------
        idx_train : ndarray
            The training set indices for that split.
        idx_test : ndarray
            The testing set indices for that split.
        """
        # Convert to DataFrame if needed, preserving index
        if isinstance(X, pd.Series):
            X_df = X.to_frame()
            original_index = X.index
        elif isinstance(X, pd.DataFrame):
            X_df = X.copy()
            original_index = X.index
        else:
            X_df = pd.DataFrame(X)
            original_index = X_df.index

        # Extract datetime column or index and validate early
        if self.time_col == 'index':
            # Check if the index is a DatetimeIndex
            if isinstance(original_index, pd.DatetimeIndex):
                dates = original_index
            else:
                raise ValueError("Index must be datetime type")
        else:
            if self.time_col not in X_df.columns:
                raise ValueError(
                    f"Column '{self.time_col}' not found in X"
                )
            # Column must already be datetime type
            if not pd.api.types.is_datetime64_any_dtype(X_df[self.time_col]):
                raise ValueError(
                    f"Column '{self.time_col}' must be of datetime type"
                )
            dates = X_df[self.time_col]

        # Create a DataFrame with dates and original indices
        df = pd.DataFrame({
            'date': dates,
            'original_idx': range(len(dates))
        })

        # Sort by date to handle shuffled data
        df = df.sort_values('date').reset_index(drop=True)

        # Get unique year-month pairs
        # Convert dates to periods
        if isinstance(df['date'].iloc[0], pd.Timestamp):
            df['year_month'] = pd.DatetimeIndex(df['date']).to_period('M')
        else:
            df['year_month'] = df['date'].dt.to_period('M')
        unique_months = df['year_month'].unique()
        unique_months = sorted(unique_months)

        # Generate splits: for each consecutive month pair
        for i in range(len(unique_months) - 1):
            train_month = unique_months[i]
            test_month = unique_months[i + 1]

            # Get indices for train and test months
            train_mask = df['year_month'] == train_month
            test_mask = df['year_month'] == test_month

            # Get original indices (before sorting)
            idx_train = df.loc[train_mask, 'original_idx'].values
            idx_test = df.loc[test_mask, 'original_idx'].values

            # Convert to numpy array of integers
            idx_train = np.asarray(idx_train, dtype=int)
            idx_test = np.asarray(idx_test, dtype=int)

            yield idx_train, idx_test
