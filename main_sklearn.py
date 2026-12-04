import os
import numpy as np
import cv2 as cv
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_score, recall_score, f1_score

BASE_DIR = r"C:\Users\24521718\Documents\DS102\LAB\B4\dataset\chest_xray"
LABEL = {
    "NORMAL": 1,
    "PNEUMONIA": -1
}

if __name__ == "__main__":
    data = {}
    for split in ["TRAIN", "TEST"]:
        images = []
        labels = []
        for folder in os.listdir(os.path.join(BASE_DIR, split)):
            label = folder
            for img_file in os.listdir(os.path.join(BASE_DIR, split, folder)):
                img = cv.imread(os.path.join(BASE_DIR, split, folder, img_file), cv.IMREAD_GRAYSCALE)
                img = cv.resize(img, (512, 512), interpolation=cv.INTER_NEAREST_EXACT)
                img = img.reshape(-1)
                images.append(img)
                labels.append(LABEL[label])
        data[split] = (np.array(images), np.array(labels))

    X_train, y_train = data["TRAIN"]
    X_test, y_test = data["TEST"]

    model = LinearSVC(C=1.0, loss="hinge", max_iter=100)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
    }
    print ("Result")
    for metric in metrics:
        print  (f"{metric}: {metrics[metric]}")
