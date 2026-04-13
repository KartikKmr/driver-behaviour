import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


# ==============================
# 📊 CONFUSION MATRIX
# ==============================
def plot_confusion_matrix(y_test, y_pred):

    cm = confusion_matrix(y_test, y_pred)

    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.colorbar()

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(len(cm)):
        for j in range(len(cm)):
            plt.text(j, i, cm[i][j], ha='center', va='center')

    plt.show()


# ==============================
# 📈 RISK SCORE DISTRIBUTION
# ==============================
def plot_risk_distribution(risk_scores):

    plt.figure()
    plt.hist(risk_scores, bins=20)
    plt.title("Driver Risk Score Distribution")
    plt.xlabel("Risk Score")
    plt.ylabel("Frequency")
    plt.show()


# ==============================
# 📉 FEATURE IMPORTANCE
# ==============================
def plot_feature_importance(model):

    importance = model.feature_importances_

    plt.figure()
    plt.bar(range(len(importance)), importance)
    plt.title("Feature Importance")
    plt.xlabel("Features")
    plt.ylabel("Importance")
    plt.show()


# ==============================
# 📊 PREDICTION vs ACTUAL
# ==============================
def plot_predictions(y_test, y_pred):

    plt.figure()
    plt.plot(y_test[:100], label="Actual")
    plt.plot(y_pred[:100], label="Predicted")

    plt.legend()
    plt.title("Prediction vs Actual (First 100 Samples)")
    plt.show()