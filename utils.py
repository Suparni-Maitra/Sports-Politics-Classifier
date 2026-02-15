import os
import random

# Load data from folders
# sport = 0, politics = 1
def load_data(sport_folder, politics_folder):

    texts = []
    labels = []

    #this section loads the text files from the sport folder and assigns them a label of 0
    for filename in os.listdir(sport_folder):

        path = os.path.join(sport_folder, filename)

        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                texts.append(f.read().strip())
                labels.append(0)

   #this section loads the text files from the politics folder and assigns them a label of 1
    for filename in os.listdir(politics_folder):

        path = os.path.join(politics_folder, filename)

        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                texts.append(f.read().strip())
                labels.append(1) 
    return texts, labels


#this function splits the dataset into training and testing sets based on a specified test ratio of 80% and 20%
def train_test_split(texts, labels, test_ratio=0.2):

    data = list(zip(texts, labels))
    random.shuffle(data)

    split = int(len(data) * (1 - test_ratio))

    train = data[:split]
    test = data[split:]

    X_train, y_train = zip(*train)
    X_test, y_test = zip(*test)

    return list(X_train), list(X_test), list(y_train), list(y_test)
