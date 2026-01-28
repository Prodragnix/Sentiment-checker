import requests
import json
import time

API_URL = "https://router.huggingface.co/hf-inference/models/cardiffnlp/twitter-roberta-base-sentiment"

headers = {
    "Authorization": "Bearer YOUR API KEY",
    "Content-Type": "application/json"
}

def ask_hf(text, retries=3):
    payload = {"inputs": text}

    for attempt in range(retries):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=60)

            if response.status_code == 503:
                print("Model loading… retrying")
                time.sleep(5)
                continue

            if response.status_code == 200:
                return response.json()

            raise RuntimeError(f"HF ERROR {response.status_code}: {response.text}")

        except requests.exceptions.Timeout:
            if attempt < retries - 1:
                print("Timeout… retrying")
                time.sleep(2)
            else:
                raise

def main():
    text = input("Enter text to analyze sentiment: ")

    try:
        raw = ask_hf(text)

        # twitter-roberta-base-sentiment returns: [[{label, score}, ...]]
        preds = raw[0]  
        best = max(preds, key=lambda x: x["score"])

        print("\nSentiment:", best["label"])
        print("Confidence:", round(best["score"] * 100, 2), "%")

    except Exception as e:
        print("ERROR:", e)

if __name__ == "__main__":
    main()
