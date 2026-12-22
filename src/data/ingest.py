# data ingestion pipeline


from pathlib import Path
import pandas as pd


def ingest_data():
    # 1. Define dataset path
    project_root = Path(__file__).resolve().parents[2]
    file_path = project_root / "data" / "raw" / "hour.csv"

    # 2. Check whether dataset exists
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {file_path}"
        )

    # 3. Load dataset
    df = pd.read_csv(file_path)

    # 4. Display dataset dimensions
    print("\n--- Dataset Shape ---")
    print(df.shape)

    # 5. Display column names
    print("\n--- Column Names ---")
    print(df.columns.tolist())

    # 6. Display first five rows
    print("\n--- First Five Rows ---")
    print(df.head())

    # 7. Check missing values
    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    # 8. Check duplicate rows
    print("\n--- Duplicate Rows ---")
    print(df.duplicated().sum())

    return df


if __name__ == "__main__":
    data = ingest_data()
