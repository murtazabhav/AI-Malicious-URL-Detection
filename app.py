import joblib


model = joblib.load("url_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def predict_url(url):
    url_vectorized = vectorizer.transform([url])
    prediction = model.predict(url_vectorized)[0]

    if prediction == 1:
        return " MALICIOUS URL"
    else:
        return " SAFE URL"


if __name__ == "__main__":
    print(" Malicious URL Detection System")
    print("Type 'exit' to quit\n")

    while True:
        url = input("Enter URL: ")

        if url.lower() == "exit":
            print("Exiting...")
            break

        result = predict_url(url)
        print("Result:", result)
        print("-" * 40)

