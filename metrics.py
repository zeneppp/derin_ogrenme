"""Tüm modellerin (taban çizgileri, model A, model B) ortak ölçüm fonksiyonu."""
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def evaluate(y_true, y_pred):
    """0/1 etiketleri karşılaştırır. Olasılıklar önce 0.5 eşiğiyle 0/1'e çevrilmelidir."""
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "churn_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "churn_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "karisiklik_matrisi": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
