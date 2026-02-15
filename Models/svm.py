class LinearSVM:

    def fit(self, X, y, lr=0.001, epochs=30, C=1):

        n_features = len(X[0])
        self.w = [0.0] * n_features
        self.b = 0.0

        #this part converts the labels to -1 and 1 for SVM training
        y = [1 if label == 1 else -1 for label in y]

        for _ in range(epochs):

            for xi, yi in zip(X, y):

                condition = yi * (sum(w * x for w, x in zip(self.w, xi)) + self.b)

                if condition >= 1:
                    #this section applies the regularization term to the weights when the prediction is correct
                    for i in range(n_features):
                        self.w[i] -= lr * (2 * self.w[i])
                else:
                    #this code updates the weights and bias when the prediction is incorrect, using the hinge loss gradient
                    for i in range(n_features):
                        self.w[i] -= lr * (2 * self.w[i] - C * yi * xi[i])
                    self.b -= lr * (-C * yi)

    def predict(self, X):

        preds = []

        for xi in X:
            score = sum(w * x for w, x in zip(self.w, xi)) + self.b
            preds.append(1 if score >= 0 else 0)

        return preds
