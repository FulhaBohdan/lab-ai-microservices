from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = FastAPI(title="AI Sentiment Microservice")

texts = [
    "I love this product, it is amazing and great",
    "Awesome experience, very happy and satisfied",
    "Best service ever, highly recommended",
    "Terrible quality, worst experience ever",
    "I hate this, very bad and disappointing",
    "Awful support, broken and useless"
]
labels = ["Positive", "Positive", "Positive", "Negative", "Negative", "Negative"]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)
model = MultinomialNB()
model.fit(X, labels)

class TextRequest(BaseModel):
    text: str

@app.post("/predict")
def predict_sentiment(req: TextRequest):
    vec = vectorizer.transform([req.text])
    prediction = model.predict(vec)[0]
    proba = max(model.predict_proba(vec)[0])
    return {
        "service": "ai-service",
        "sentiment": prediction,
        "confidence": round(float(proba) * 100, 2)
    }
