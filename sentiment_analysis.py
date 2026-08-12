import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# -----------------------------------
# 1. Load Dataset
# -----------------------------------

columns = [
    "target",
    "id",
    "date",
    "flag",
    "user",
    "text"
]

df = pd.read_csv(
    "twitter_sentiment.csv",
    encoding="latin-1",
    names=columns
)

print("\n========== FIRST 5 ROWS ==========")
print(df.head())


# -----------------------------------
# 2. Dataset Information
# -----------------------------------

print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


# -----------------------------------
# 3. Keep Required Columns
# -----------------------------------

df = df[["target", "text"]]

df = df.dropna()

print("\n========== DATA AFTER CLEANING ==========")
print(df.shape)


# -----------------------------------
# 4. Convert Sentiment Labels
# -----------------------------------

# Sentiment140:
# 0 = Negative
# 4 = Positive

df["sentiment"] = df["target"].map({
    0: "Negative",
    4: "Positive"
})

df = df.dropna(subset=["sentiment"])


# -----------------------------------
# 5. Text Cleaning
# -----------------------------------

def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


df["clean_text"] = df["text"].apply(clean_text)


print("\n========== CLEANED TEXT ==========")
print(df[["text", "clean_text"]].head())


# -----------------------------------
# 6. Sentiment Distribution
# -----------------------------------

print("\n========== SENTIMENT DISTRIBUTION ==========")
print(df["sentiment"].value_counts())

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="sentiment"
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")

plt.tight_layout()
plt.savefig("sentiment_distribution.png")
plt.show()


# -----------------------------------
# 7. Prepare Data for Machine Learning
# -----------------------------------

X = df["clean_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -----------------------------------
# 8. TF-IDF Vectorization
# -----------------------------------

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# -----------------------------------
# 9. Train Logistic Regression Model
# -----------------------------------

model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train_tfidf, y_train)


# -----------------------------------
# 10. Make Predictions
# -----------------------------------

y_pred = model.predict(X_test_tfidf)


# -----------------------------------
# 11. Model Evaluation
# -----------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_test, y_pred))


# -----------------------------------
# 12. Confusion Matrix
# -----------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Negative", "Positive"]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# -----------------------------------
# 13. Sample Predictions
# -----------------------------------

sample_texts = [
    "I love this product, it is amazing!",
    "This is the worst experience ever."
]

sample_cleaned = [
    clean_text(text)
    for text in sample_texts
]

sample_vectors = vectorizer.transform(sample_cleaned)

sample_predictions = model.predict(sample_vectors)

print("\n========== SAMPLE PREDICTIONS ==========")

for text, prediction in zip(
    sample_texts,
    sample_predictions
):
    print(f"Text: {text}")
    print(f"Predicted Sentiment: {prediction}")
    print()


print("========== SENTIMENT ANALYSIS COMPLETED SUCCESSFULLY ==========")