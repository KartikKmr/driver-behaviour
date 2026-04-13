import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 🔥 Import visualization file
from step5_visualization import (
    plot_confusion_matrix,
    plot_risk_distribution,
    plot_feature_importance,
    plot_predictions
)


# ==============================
# 🚀 TRAIN MODEL
# ==============================
def train_model(X_train, y_train):

    # Handle imbalance
    scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )

    model.fit(X_train, y_train)

    print("✅ XGBoost Model Trained")

    return model


# ==============================
# 📊 EVALUATE MODEL
# ==============================
def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    print("\n📊 Evaluation:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nReport:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    return y_pred


# ==============================
# ⚠️ RISK SCORE
# ==============================
def risk_score(model, X_test):

    probs = model.predict_proba(X_test)
    risk = probs[:, 1]

    print("\n⚠️ Risk Scores (first 10):")
    print(risk[:10])

    return risk


# ==============================
# ▶️ MAIN PIPELINE
# ==============================
if __name__ == "__main__":
    from step1_load_data import load_data
    from step2_preprocessing import preprocess_data
    from step3_features import feature_engineering

    # 🔁 Load + preprocess
    df = load_data("features_data.csv")  # ⚠️ change if needed
    df = preprocess_data(df)

    # 🔁 Features
    X_train, X_test, y_train, y_test = feature_engineering(df)

    # 🔁 Train
    model = train_model(X_train, y_train)

    # 🔁 Evaluate
    y_pred = evaluate_model(model, X_test, y_test)

    # 🔁 Risk score
    risk = risk_score(model, X_test)

    # ==============================
    # 📊 VISUALIZATION
    # ==============================
    plot_confusion_matrix(y_test, y_pred)
    plot_risk_distribution(risk)
    plot_feature_importance(model)
    plot_predictions(y_test, y_pred)

    # ==============================
    # 🔍 SINGLE SAMPLE TEST (FIXED)
    # ==============================
    sample = X_test[0].reshape(1, -1)

    pred = model.predict(sample)
    prob = model.predict_proba(sample)[0][1]

    print("\n🚗 Sample Prediction:")
    print("Driving Type:", "Aggressive" if pred[0] == 1 else "Normal")
    print("Risk Score:", prob)