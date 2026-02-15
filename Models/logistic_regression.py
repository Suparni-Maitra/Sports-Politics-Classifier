import math
import random

class LogisticRegression:
#thsi part calculates the sigmoid function and maps the value to a 0,1 range
    def sigmoid(self, z):
        return 1 / (1 + math.exp(-z))
#this part trains the logistic regression model using gradient descent for 30 epochs
    def fit(self, X, y, lr=0.01, epochs=30):

        n_features=len(X[0])
        self.w=[0.0]*n_features
        self.b=0.0

        for _ in range(epochs):
            for xi,yi in zip(X,y):

                z=sum(w*x for w,x in zip(self.w,xi))+self.b
                pred=self.sigmoid(z)

                error=pred-yi

                for i in range(n_features):
                    self.w[i]-=lr*error*xi[i]

                self.b-=lr*error
#this part predicts the class for a given vector using the learned weights and bias
    def predict(self, X):

        preds=[]

        for xi in X:
            z=sum(w*x for w,x in zip(self.w, xi))+self.b
            p=self.sigmoid(z)
            preds.append(1 if p >= 0.5 else 0)

        return preds
