import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
from tqdm import tqdm

class SVM:
    def __init__(self, C: float = 1.0, lr: float = 0.01, epochs: int = 100):
        self.w = None
        self.b = 0.0
        self.C = C
        self.lr = lr
        self.epochs = epochs

    def fit(self, X: np.ndarray, y: np.ndarray):
        N, d = X.shape
        self.w = np.zeros((d, ), dtype=np.float32)
        self.b = 0.0

        with tqdm(range(self.epochs)) as pb:
            for epoch in range(self.epochs):
                for i in np.random.permutation(N):
                    X_i = X[i].astype(np.float32)
                    a_i = y[i]
                    y_i = self.decision_function(X_i)

                    if a_i * y_i > 1:
                        delta_w = self.w / N
                        delta_b = 0.0
                    else:
                        delta_w = self.w / N - self.C * a_i * X_i
                        delta_b = -self.C * a_i

                    self.w = self.w - self.lr * delta_w
                    self.b = self.b - self.lr * delta_b

                    loss = self.loss_fn(a_i, y_i)

                pb.update(1)
                pb.set_description(
                    f"Training | Epoch {epoch + 1}/{self.epochs} | Loss: {loss:.4f}"
                )

    def loss_fn(self, y_true: np.ndarray, y_predicted: np.ndarray):
        return 0.5 * (self.w @ self.w) + self.C * max(0.0, 1 - y_true * y_predicted)

    def decision_function(self, X: np.ndarray):
        return X @ self.w + self.b

    def predict(self, X: np.ndarray):
        y = self.decision_function(X.astype(np.float32))
        return np.where(y >= 0, 1, -1)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray):
        y_predicted = self.predict(X)

        P = precision_score(y_true, y_predicted)
        R = recall_score(y_true, y_predicted)
        F = f1_score(y_true, y_predicted)

        return {
            "precision": P,
            "recall": R,
            "f1_score": F
        }
