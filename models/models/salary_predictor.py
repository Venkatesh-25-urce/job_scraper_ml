import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

def salary_prediction():
    print("💰 Building Salary Prediction Model...")

    df = pd.read_csv("data/processed/jobs_cleaned.csv")

    # Keep required columns
    df = df[['title', 'company', 'location', 'salary']]

    # Encode categorical variables
    le_title = LabelEncoder()
    le_company = LabelEncoder()
    le_location = LabelEncoder()

    df['title'] = le_title.fit_transform(df['title'])
    df['company'] = le_company.fit_transform(df['company'])
    df['location'] = le_location.fit_transform(df['location'])

    X = df[['title', 'company', 'location']]
    y = df['salary']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)

    print(f"✅ Model trained successfully")
    print(f"📉 Mean Absolute Error: {round(mae, 2)}")

if __name__ == "__main__":
    salary_prediction()
