import pandas as pd
import joblib
import re
import string
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# ------------------ Preprocessing ------------------

def preprocess_text(text):
    # Lowercase
    text = text.lower()

    # Keep URLs
    url_pattern = r'(https?://\S+|www\.\S+|\S+\.com)'
    urls = re.findall(url_pattern, text)
    
    # Remove punctuation but keep .com, http, etc.
    text = re.sub(r'[^a-zA-Z0-9\s:.\/_-]', '', text)

    # Add phishing-related keywords manually
    phishing_keywords = ['click', 'verify', 'login', 'urgent', 'account', 'download', 'payment']
    text += ' ' + ' '.join([word for word in phishing_keywords if word in text])

    return text

# ------------------ Load Dataset ------------------

df = pd.read_csv("data/custom_emails.csv")
df.columns = df.columns.str.strip().str.lower()
# Remove any rows where 'class' is literally 'class' or NaN
df = df[df['class'].astype(str).str.lower() != 'class']
df = df.dropna(subset=['class'])

# Now safely convert to int
df['class'] = df['class'].astype(int)
print("Loaded columns:", df.columns.tolist())
print(df.head())

# Check if necessary columns exist
if 'text' not in df.columns or 'class' not in df.columns:
    raise ValueError("CSV file must contain 'text' and 'class' columns.")

# ------------------ Preprocess ------------------

df['text'] = df['text'].astype(str).apply(preprocess_text)

print("\nClass distribution:\n", df['class'].value_counts())

# ------------------ Vectorization ------------------

vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X = vectorizer.fit_transform(df['text'])
y = df['class']

# ------------------ Train-Test Split ------------------

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ------------------ Model Training ------------------

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# ------------------ Evaluation ------------------

y_pred = clf.predict(X_test)
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, zero_division=1))

# ------------------ Save Model and Vectorizer ------------------

joblib.dump(clf, "model/rf_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")
print("\n✅ Model and vectorizer saved!")