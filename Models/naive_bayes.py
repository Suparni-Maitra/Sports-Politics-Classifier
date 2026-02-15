import math
from collections import Counter

class NaiveBayes:

    def fit(self, X, y):

        self.classes = set(y)
        self.class_probs = {}
        self.word_counts = {}
        self.total_words = {}

        vocab_size = len(X[0])
#thsi part calculates the class probabilities and word counts for each class
        for c in self.classes:
            X_c = [X[i] for i in range(len(X)) if y[i] == c]

            self.class_probs[c] = len(X_c) / len(X)

            counts = [0] * vocab_size
            for vec in X_c:
                for i in range(vocab_size):
                    counts[i] += vec[i]

            self.word_counts[c] = counts
            self.total_words[c] = sum(counts)
#this part predicts the class for a given vector using the learned probabilities
    def predict_one(self, vec):

        scores = {}

        for c in self.classes:

            log_prob = math.log(self.class_probs[c])

            for i in range(len(vec)):

                count = self.word_counts[c][i]

                # Laplace smoothing
                prob = (count + 1) / (self.total_words[c] + len(vec))

                log_prob += vec[i] * math.log(prob)

            scores[c] = log_prob

        return max(scores, key=scores.get)

    def predict(self, X):
        return [self.predict_one(v) for v in X]
