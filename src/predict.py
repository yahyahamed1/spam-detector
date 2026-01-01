import joblib
from preprocess import clean_text


class SpamDetector:
    def __init__(self,
                 model_path="models/logistic_spam_model.pkl",
                 vectorizer_path="models/tfidf_vectorizer.pkl"):
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)


    def predict(self, message:str) -> str :
        clean_msg = clean_text(message)
        vec = self.vectorizer.transform([clean_msg])
        prediction = self.model.predict(vec)[0]

        return "SPAM" if prediction == 1 else "HAM"
    

if __name__ == "__main__":
    detector = SpamDetector()

    msg = "Hey, are we still meeting today?"
    print(detector.predict(msg))