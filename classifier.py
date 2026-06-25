"""
SVM classifier for AOI object recognition.
Trains on synthetic data; persists model to disk.
"""
import os
import pickle
import time
import numpy as np
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

MODEL_PATH = os.path.join(os.path.dirname(__file__), "svm_model.pkl")
CLASSES = ["arruela", "porca", "parafuso"]


def train(X, y, test_size=0.2, C=10.0, kernel="rbf", gamma="scale"):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    t0 = time.perf_counter()
    base_svm = SVC(C=C, kernel=kernel, gamma=gamma, random_state=42)
    svm = CalibratedClassifierCV(base_svm, ensemble=False)
    svm.fit(X_train_s, y_train)
    train_time = time.perf_counter() - t0

    y_pred = svm.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"svm": svm, "scaler": scaler}, f)

    return {
        "accuracy": acc,
        "error_pct": (1 - acc) * 100,
        "train_time": train_time,
        "report": report,
        "confusion_matrix": cm,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "support_vectors": int(svm.calibrated_classifiers_[0].estimator.n_support_.sum()),
    }


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
    return data["svm"], data["scaler"]


def predict(features_list, svm=None, scaler=None):
    """Predict class for list of feature vectors. Returns list of (label, confidence)."""
    if svm is None:
        svm, scaler = load_model()
    if svm is None or not features_list:
        return []
    X = np.array(features_list, dtype=np.float32)
    X_s = scaler.transform(X)
    labels = svm.predict(X_s)
    probs = svm.predict_proba(X_s)
    return [(str(label), float(prob.max())) for label, prob in zip(labels, probs)]
