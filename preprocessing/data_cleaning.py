import pandas as pd
import re
import os

def clean_job_data():
    print("🧹 Cleaning job data...")

    input_path = "data/raw/jobs_raw.csv"
    output_path = "data/processed/jobs_cleaned.csv"

    # Create output directory if not exists
    os.makedirs("data/processed", exist_ok=True)

    # Load raw data
    df = pd.read_csv(input_path)

    print(f"📊 Raw data shape: {df.shape}")

    # Rename common Kaggle column names if needed
    rename_map = {
        'job_title': 'title',
        'company_name': 'company',
        'job_location': 'location'
    }
    df.rename(columns=rename_map, inplace=True)

    # Keep only required columns if they exist
    required_cols = ['title', 'company', 'location']
    df = df[[col for col in required_cols if col in df.columns]]

    # Drop duplicates & missing values
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)

    # Text cleaning
    def clean_text(text):
        text = re.sub(r'[^a-zA-Z ]', '', str(text))
        return text.lower().strip()

    for col in df.columns:
        df[col] = df[col].apply(clean_text)

    # Save cleaned data
    df.to_csv(output_path, index=False)

    print(f"✅ Cleaned data saved to {output_path}")
    print(f"📊 Cleaned data shape: {df.shape}")

if __name__ == "__main__":
    clean_job_data()
 