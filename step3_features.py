import numpy as np
from sklearn.model_selection import train_test_split

def create_windows(df, window_size=10):

    features = []
    labels = []

    for i in range(len(df) - window_size):
        window = df.iloc[i:i+window_size]

        feat = []

        # For each column (except Class)
        for col in ['AccX','AccY','AccZ','GyroX','GyroY','GyroZ']:
            feat.append(window[col].mean())
            feat.append(window[col].std())
            feat.append(window[col].max())

        features.append(feat)

        # Label = last row in window
        labels.append(window['Class'].iloc[-1])

    return np.array(features), np.array(labels)


def feature_engineering(df):

    X, y = create_windows(df, window_size=10)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("✅ Time-Series Features Created")
    print("Train Shape:", X_train.shape)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    from step1_load_data import load_data
    from step2_preprocessing import preprocess_data

    df = load_data("train_motion_data.csv")
    df = preprocess_data(df)

    X_train, X_test, y_train, y_test = feature_engineering(df)