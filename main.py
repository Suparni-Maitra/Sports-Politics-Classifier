from utils import load_data, train_test_split
from features import *

from Models.naive_bayes import NaiveBayes
from Models.logistic_regression import LogisticRegression
from Models.svm import LinearSVM


def accuracy(y_true, y_pred):
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true)

#this loads the datasets from the data folders

texts, labels = load_data("data/sport", "data/politics")

X_train_text, X_test_text, y_train, y_test = train_test_split(texts, labels)
#thsi function runs and evaluates all the models on the given features
def evaluate(X_train, X_test, y_train, y_test):

    results = {}

    # Naive Bayes
    nb = NaiveBayes()
    nb.fit(X_train, y_train)
    results["Naive Bayes"] = accuracy(y_test, nb.predict(X_test))

    # Logistic Regression
    lr = LogisticRegression()
    lr.fit(X_train, y_train)
    results["Logistic Regression"] = accuracy(y_test, lr.predict(X_test))

    # SVM
    svm = LinearSVM()
    svm.fit(X_train, y_train)
    results["SVM"] = accuracy(y_test, svm.predict(X_test))

    return results

#this oart build the vocabulary using Bag of words (unigrams)
vocab = build_vocab(X_train_text, ngram=1, max_features=3000)


X_train = vectorize_all_bow(X_train_text, vocab, ngram=1)
X_test = vectorize_all_bow(X_test_text, vocab, ngram=1)

print("\n=== Bag of Words (Unigrams) ===")
print(evaluate(X_train, X_test, y_train, y_test))


#this oart build the vocabulary using TF-IDF (unigrams)

vocab = build_vocab(X_train_text, ngram=1, max_features=3000)

idf = compute_idf(X_train_text, vocab, ngram=1)

X_train = vectorize_all_tfidf(X_train_text, vocab, idf, ngram=1)
X_test = vectorize_all_tfidf(X_test_text, vocab, idf, ngram=1)

print("\n=== TF-IDF (Unigrams) ===")
print(evaluate(X_train, X_test, y_train, y_test))

#this oart build the vocabulary using BIgrams

vocab = build_vocab(X_train_text, ngram=1, max_features=3000)


X_train = vectorize_all_bow(X_train_text, vocab, ngram=2)
X_test = vectorize_all_bow(X_test_text, vocab, ngram=2)

print("\n=== Bigrams (BoW) ===")
print(evaluate(X_train, X_test, y_train, y_test))
