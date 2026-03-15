import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

MOVING_AVG_WINDOW = 10


def preprocess_file(filename):
    input_path = os.path.join(RAW_DIR, filename)
    output_path = os.path.join(PROCESSED_DIR, filename)

    print(f"\nProcessing: {filename}")

    df = pd.read_csv(input_path)

    # Standardize first column name to Date
    df.rename(columns={df.columns[0]: "Date"}, inplace=True)

    # Remove junk ticker row if exists
    df = df.iloc[1:].reset_index(drop=True)

    # Convert numeric columns
    numeric_cols = df.columns[1:]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    df = df.dropna()

    # Sort by Date (important!)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("Date").reset_index(drop=True)

    # ---------------------------
    # DST2V-style preprocessing
    # ---------------------------

    # 1️⃣ Moving Average
    df[numeric_cols] = df[numeric_cols].rolling(
        window=MOVING_AVG_WINDOW
    ).mean()

    df = df.dropna()

    # 2️⃣ Percentage Change
    df[numeric_cols] = df[numeric_cols].pct_change()

    df = df.dropna()

    # 3️⃣ MinMax Scaling
    scaler = MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    # Save processed file
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved processed file to {output_path}")


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    for file in os.listdir(RAW_DIR):
        if file.endswith(".csv"):
            preprocess_file(file)


if __name__ == "__main__":
    main()