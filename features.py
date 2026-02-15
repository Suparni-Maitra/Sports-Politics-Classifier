import math
from collections import Counter
#this function tokenizes the input text by converting it to lowercase and splitting it into words based on whitespace
def tokenize(text):
    return text.lower().split()
#this function creates n-grams from a list of words, where n is specified as an argument.
def make_ngrams(words, n):
    if n == 1:
        return words
    return [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]
# function build the vocabulary of most frequent tokens
def build_vocab(texts, ngram=1, max_features=1500):
    freq = {}
    for text in texts:
        words = tokenize(text)
        tokens = make_ngrams(words, ngram)

        for token in tokens:
            freq[token] = freq.get(token, 0) + 1

    #this sorts the tokens by frequency
    sorted_tokens = sorted(freq.items(), key=lambda x: x[1], reverse=True)

    vocab = {}
    for i, (token, _) in enumerate(sorted_tokens[:max_features]):
        vocab[token] = i

    return vocab

#this does the vectorization using Bag of Words (unigrams) by counting the occurrences of each token in the vocabulary for a given text
def vectorize_bow(text, vocab, ngram=1):
    vec = [0] * len(vocab)
    words = tokenize(text)
    tokens = make_ngrams(words, ngram)
    for t in tokens:
        if t in vocab:
            vec[vocab[t]] += 1
    return vec


def vectorize_all_bow(texts, vocab, ngram=1):
    return [vectorize_bow(t, vocab, ngram) for t in texts]
#this dunction computes the Inverse Document Frequency (IDF) for each token in the vocabulary 
def compute_idf(texts, vocab, ngram=1):

    N = len(texts)
    df = [0] * len(vocab)
    for text in texts:
        words = tokenize(text)
        tokens = set(make_ngrams(words, ngram))
        for t in tokens:
            if t in vocab:
                df[vocab[t]] += 1
    idf = [math.log((N + 1) / (d + 1)) + 1 for d in df]
    return idf


def vectorize_tfidf(text, vocab, idf, ngram=1):

    vec = [0] * len(vocab)

    words = tokenize(text)
    tokens = make_ngrams(words, ngram)

    tf_counts = Counter(tokens)

    for t, count in tf_counts.items():
        if t in vocab:
            i = vocab[t]
            vec[i] = count * idf[i]

    return vec


def vectorize_all_tfidf(texts, vocab, idf, ngram=1):
    return [vectorize_tfidf(t, vocab, idf, ngram) for t in texts]
