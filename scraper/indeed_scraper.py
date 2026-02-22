import requests
from bs4 import BeautifulSoup
import pandas as pd
import os

def scrape_jobs(keyword="machine learning engineer"):
    print("🔍 Scraping jobs...")

    os.makedirs("data/raw", exist_ok=True)

    url = f"https://www.indeed.com/jobs?q={keyword.replace(' ', '+')}"
    headers = {"User-Agent": "Mozilla/5.0"}

    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.text, "html.parser")

    jobs = []

    for job in soup.find_all("div", class_="job_seen_beacon"):
        title = job.find("h2")
        company = job.find("span", class_="companyName")
        location = job.find("div", class_="companyLocation")

        jobs.append({
            "title": title.text.strip() if title else "",
            "company": company.text.strip() if company else "",
            "location": location.text.strip() if location else ""
        })

    df = pd.DataFrame(jobs)
    df.to_csv("data/raw/jobs_raw.csv", index=False)

    print(f"✅ Scraped {len(df)} jobs")
    print("📁 Saved to data/raw/jobs_raw.csv")


if __name__ == "__main__":
    scrape_jobs()
