import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from preprocess import clean_text



def main():
    df = pd.read_csv("data/spam.csv", encoding ="latin-1")
    df = df[['v1','v2']]
    df.columns = ['label','message']

    df['label_num'] = df['label'].map({'ham':0,'spam':1})
    df['clean_message'] = df['message'].apply(clean_text)

    tfidf = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1,2)
    )
    X = tfidf.fit_transform(df['clean_message'])
    y = df['label_num']

    X_train , X_test , y_train , y_test = train_test_split(
        X,y,
        test_size = 0.2,
        random_state= 42,
        stratify= y
    )

    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced'
    )

    model.fit(X_train, y_train)


    joblib.dump(model,"models/logistic_spam.pkl")
    joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")


    print("model and vectorizer saved.")


if __name__ == "__main__":
    main()