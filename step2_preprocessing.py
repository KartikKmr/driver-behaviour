def preprocess_data(df):

    # Convert Class to numeric
    df['Class'] = df['Class'].map({
        'AGGRESSIVE': 1,
        'NORMAL': 0
    })

    # 🔥 FIX: don't delete data
    df = df.fillna(0)

    # Drop Timestamp
    if 'Timestamp' in df.columns:
        df = df.drop(columns=['Timestamp'])

    print("✅ Preprocessing Done")
    print(df.head())

    return df


if __name__ == "__main__":
    from step1_load_data import load_data

    df = load_data("train_motion_data.csv")
    df = preprocess_data(df)