from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

X = [
    "buy cheap now",
    "limited offer free",
    "hi there friend",
    "let's catch up soon",
    "click this link",
    "hello, how are you"
]
y = ["spam", "spam", "ham", "ham", "spam", "ham"]

# Use built-in tokenizer (no custom tokenizer!)
model = Pipeline([
    ('vectorizer', TfidfVectorizer(max_features=1000)),  # ← fixed!
    ('classifier', MultinomialNB())
])

model.fit(X, y)
joblib.dump(model, "spam_model.pkl", compress=3)

print("✅ Model saved")

