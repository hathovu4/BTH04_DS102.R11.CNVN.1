import os
import numpy as np
import cv2 as cv
from svm import SVM
BASE_DIR = r"C:\Users\24521718\Documents\DS102\LAB\B4\dataset\chest_xray" #TRAIN, TEST, DEV
LABEL = {
    "NORMAL": 1,
    "PNEUMONIA": -1
}
def get_data(split: str = "TRAIN"):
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

    X_train = np.array(images)
    y_train = np.array(labels)

    return X_train, y_train

if __name__ == "__main__":
    X_train, y_train = get_data("TRAIN")
    X_test, y_test = get_data("TEST")
    X_dev, y_dev = get_data("val")

    model = SVM(
        C=1.0,
        epochs=100,
        lr = 0.1
    )

    model.fit(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)
    print ("Result")
    for metric in metrics:
        print  (f"{metric}: {metrics[metric]}")
