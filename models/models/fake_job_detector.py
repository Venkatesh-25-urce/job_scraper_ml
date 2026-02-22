import pandas as pd

# Suspicious keywords often used in fake or low-quality job posts
SUSPICIOUS_KEYWORDS = [
    "easy money",
    "no experience",
    "work from home",
    "wfh",
    "urgent",
    "immediate joining",
    "earn fast",
    "part time",
    "quick income",
    "limited seats"
]

def is_suspicious(text):
    """
    Flags a job as suspicious only if TWO OR MORE
    suspicious keywords are present.
    This reduces false positives.
    """
    text = text.lower()
    count = 0
    for keyword in SUSPICIOUS_KEYWORDS:
        if keyword in text:
            count += 1
    return 1 if count >= 2 else 0


def detect_fake_jobs():
    print("🕵️ Fake Job Detection Module (Improved)")

    # Load cleaned job data
    df = pd.read_csv("data/processed/jobs_cleaned.csv")

    # Combine all text columns into one field
    df["combined_text"] = df.apply(lambda x: " ".join(x.astype(str)), axis=1)

    # Apply suspicious detection
    df["suspicious"] = df["combined_text"].apply(is_suspicious)

    # Filter suspicious jobs
    fake_jobs = df[df["suspicious"] == 1]

    print(f"\n🚨 Potential Fake Jobs Detected: {len(fake_jobs)}\n")

    if len(fake_jobs) == 0:
        print("✅ No suspicious jobs found.")
    else:
        # Show only first 5 to avoid flooding terminal
        for _, row in fake_jobs.head(5).iterrows():
            print(
                f"Job: {row['title']} | "
                f"Company: {row['company']} | "
                f"⚠️ Suspicious"
            )


if __name__ == "__main__":
    detect_fake_jobs()
