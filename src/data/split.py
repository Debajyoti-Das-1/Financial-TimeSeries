# src/data/split.py

def split_dataframe(df, train_ratio=0.7, val_ratio=0.15):
    total_len = len(df)

    train_end = int(total_len * train_ratio)
    val_end = train_end + int(total_len * val_ratio)

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)

    return train_df, val_df, test_df