import pandas as pd

SUSPICIOUS_KEYWORDS = [
    "easy money",
    "no experience",
    "work from home",
    "urgent",
    "immediate joining",
    "earn fast",
    "part time"
]

def detect_fake_jobs():
    print("🕵️ Fake Job Detection Module")

    df = pd.read_csv("data/processed/jobs_cleaned.csv")

    # Combine all text fields
    df['combined_text'] = df.apply(lambda x: ' '.join(x.astype(str)), axis=1)

    def is_suspicious(text):
        text = text.lower()
        for keyword in SUSPICIOUS_KEYWORDS:
            if keyword in text:
                return 1
        return 0

    df['suspicious'] = df['combined_text'].apply(is_suspicious)

    fake_jobs = df[df['suspicious'] == 1]

    print(f"\n🚨 Potential Fake Jobs Detected: {len(fake_jobs)}\n")

    if len(fake_jobs) == 0:
        print("✅ No suspicious jobs found.")
    else:
        for _, row in fake_jobs.head(5).iterrows():
            print(
                f"Job: {row['title']} | "
                f"Company: {row['company']} | "
                f"⚠️ Suspicious"
            )

if __name__ == "__main__":
    detect_fake_jobs()
