import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    
    print("✅ Data Loaded Successfully")
    print("Shape:", df.shape)
    print(df.head())
    
    return df

if __name__ == "__main__":
    df = load_data("train_motion_data.csv")