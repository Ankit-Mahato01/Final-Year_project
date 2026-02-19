import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "symptoms1.csv")
MODEL_PATH = os.path.join(BASE_DIR, "backend", "model.pkl")
VECT_PATH = os.path.join(BASE_DIR, "backend", "vectorizer.pkl")

# Load data
df = pd.read_csv(DATA_PATH)

X = df["symptoms"].astype(str)
y = df["disease"].astype(str)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Vectorizer (restricted to avoid 100% accuracy)
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=300,
    ngram_range=(1, 1),
    min_df=3
)

X_train_vec = vectorizer.fit_transform(X_train)

# Model
model = LogisticRegression(max_iter=2000)
model.fit(X_train_vec, y_train)

# Save model properly
joblib.dump(model, MODEL_PATH)
joblib.dump(vectorizer, VECT_PATH)

print("✅ Model and vectorizer saved successfully")
print("Model path:", MODEL_PATH)
print("Vectorizer path:", VECT_PATH)