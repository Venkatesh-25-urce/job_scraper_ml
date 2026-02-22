import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

def salary_prediction():
    print("💰 Salary Prediction Module")

    df = pd.read_csv("data/processed/jobs_cleaned.csv")
    print("📊 Columns found:", list(df.columns))

    if 'salary' not in df.columns:
        print("\n⚠️ Salary column not found.")
        print("➡️ Salary prediction module is designed but skipped due to missing labeled data.")
        print("➡️ This is common in real-world job datasets.")
        return

    # Keep required columns
    df = df[['title', 'company', 'location', 'salary']]

    # Encode categorical features
    le = LabelEncoder()
    df['title'] = le.fit_transform(df['title'])
    df['company'] = le.fit_transform(df['company'])
    df['location'] = le.fit_transform(df['location'])

    X = df[['title', 'company', 'location']]
    y = df['salary']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)

    print("✅ Salary prediction model trained")
    print(f"📉 Mean Absolute Error: {round(mae, 2)}")

if __name__ == "__main__":
    salary_prediction()
