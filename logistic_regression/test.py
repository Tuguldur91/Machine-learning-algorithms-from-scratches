import numpy as np

class Logistic:
    def __init__(self):
        self.epochs = 1000
        self.learning_rate = 0.01
        self.weight = None
        self.bias = 0.0

    def sigmoid(self, z):
        # Sigmoid activation function
        return 1 / (1 + np.exp(-z))

    def forward(self, x):
        # Calculate the logits
        z = np.dot(x, self.weight) + self.bias
        return self.sigmoid(z)

    def compute_loss(self, y_pred, y_true):
        # Binary cross-entropy loss
        n = y_true.shape[0]
        loss = -np.mean(y_true * np.log(y_pred + 1e-9) + (1 - y_true) * np.log(1 - y_pred + 1e-9))
        return loss

    def train(self, x, y):
        num_samples, num_features = x.shape

        # Initialize weights and bias
        self.weight = np.zeros(num_features)
        self.bias = 0.0

        for epoch in range(self.epochs):
            # Forward pass
            y_pred = self.forward(x)

            # Compute loss
            loss = self.compute_loss(y_pred, y)

            # Gradients
            dw = np.dot(x.T, (y_pred - y)) / num_samples
            db = np.mean(y_pred - y)

            # Update weights and bias
            self.weight -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            if epoch % 100 == 0:
                print(f"Epoch {epoch}: Loss = {loss:.4f}")

    def predict(self, x):
        # Make predictions (threshold at 0.5)
        y_pred = self.forward(x)
        return (y_pred >= 0.5).astype(int)
