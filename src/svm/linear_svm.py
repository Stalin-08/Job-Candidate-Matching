
import numpy as np


class LinearSVM:
    """
    Linear Support Vector Machine implemented from scratch.

    Features:
    - Hinge loss
    - L2 regularization
    - Mini-batch subgradient descent
    - Configurable learning rate
    - Configurable regularization parameter
    """

    def __init__(
        self,
        learning_rate=0.01,
        lambda_param=0.01,
        epochs=100,
        batch_size=32,
        random_state=42
    ):

        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    # -----------------------------------------------------
    # 1. HINGE LOSS
    # -----------------------------------------------------

    def hinge_loss(self, X, y):

        margins = y * (
            X @ self.weights + self.bias
        )

        losses = np.maximum(0, 1 - margins)

        return np.mean(losses)

    # -----------------------------------------------------
    # 2. TOTAL OBJECTIVE LOSS
    # -----------------------------------------------------

    def calculate_loss(self, X, y):

        regularization = (
            self.lambda_param / 2
        ) * np.dot(self.weights, self.weights)

        return (
            regularization
            + self.hinge_loss(X, y)
        )

    # -----------------------------------------------------
    # 3. MODEL TRAINING
    # -----------------------------------------------------

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2:
            raise ValueError(
                "X must be a 2-dimensional array."
            )

        if len(X) != len(y):
            raise ValueError(
                "X and y must contain the same number of samples."
            )

        if len(X) == 0:
            raise ValueError(
                "Training dataset cannot be empty."
            )

        if not np.all(np.isin(y, [-1, 1])):
            raise ValueError(
                "Labels must contain only -1 and +1."
            )

        if self.learning_rate <= 0:
            raise ValueError(
                "Learning rate must be positive."
            )

        if self.lambda_param < 0:
            raise ValueError(
                "Lambda must be non-negative."
            )

        if self.batch_size <= 0:
            raise ValueError(
                "Batch size must be positive."
            )

        n_samples, n_features = X.shape

        # Initialize parameters.
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        rng = np.random.default_rng(
            self.random_state
        )

        self.loss_history = []

        # -------------------------------------------------
        # MINI-BATCH SUBGRADIENT DESCENT
        # -------------------------------------------------

        for epoch in range(self.epochs):

            # Shuffle training samples.
            indices = rng.permutation(n_samples)

            X_shuffled = X[indices]
            y_shuffled = y[indices]

            # Process mini-batches.
            for start in range(
                0,
                n_samples,
                self.batch_size
            ):

                end = start + self.batch_size

                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                batch_size_actual = len(X_batch)

                # Calculate margins.
                margins = y_batch * (
                    X_batch @ self.weights
                    + self.bias
                )

                # Identify margin-violating samples.
                violating = margins < 1

                # Gradient of L2 regularization.
                dw = (
                    self.lambda_param
                    * self.weights
                )

                db = 0.0

                # -----------------------------------------
                # CORRECTED HINGE LOSS SUBGRADIENT
                # -----------------------------------------

                if np.any(violating):

                    # Divide by the FULL mini-batch size.
                    dw -= np.sum(
                        X_batch[violating]
                        * y_batch[violating, np.newaxis],
                        axis=0
                    ) / batch_size_actual

                    db -= np.sum(
                        y_batch[violating]
                    ) / batch_size_actual

                # -----------------------------------------
                # UPDATE WEIGHTS AND BIAS
                # -----------------------------------------

                self.weights -= (
                    self.learning_rate * dw
                )

                self.bias -= (
                    self.learning_rate * db
                )

            # Calculate objective loss after each epoch.
            epoch_loss = self.calculate_loss(
                X,
                y
            )

            self.loss_history.append(
                epoch_loss
            )

            if (epoch + 1) % 10 == 0:

                print(
                    f"Epoch {epoch + 1}/{self.epochs} "
                    f"| Loss: {epoch_loss:.6f}"
                )

        return self

    # -----------------------------------------------------
    # 4. DECISION FUNCTION
    # -----------------------------------------------------

    def decision_function(self, X):

        if self.weights is None:
            raise ValueError(
                "Model has not been trained. Call fit() first."
            )

        X = np.asarray(X, dtype=float)

        return (
            X @ self.weights
            + self.bias
        )

    # -----------------------------------------------------
    # 5. PREDICTION
    # -----------------------------------------------------

    def predict(self, X):

        scores = self.decision_function(X)

        return np.where(
            scores >= 0,
            1,
            -1
        )

    # -----------------------------------------------------
    # 6. SIGMOID SCORES (NOT CALIBRATED PROBABILITIES)
    # -----------------------------------------------------

    def predict_proba(self, X):

        scores = self.decision_function(X)

        scores = np.clip(
            scores,
            -50,
            50
        )

        positive_probability = (
            1 / (1 + np.exp(-scores))
        )

        return np.column_stack([
            1 - positive_probability,
            positive_probability
        ])
