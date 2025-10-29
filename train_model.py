import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, 
    classification_report, 
    confusion_matrix, 
    precision_score, 
    recall_score, 
    f1_score
)

# --- Load dataset ---
df = pd.read_csv("Training.csv")

# Check if 'prognosis' column exists
if 'prognosis' not in df.columns:
    potential_cols = [col for col in df.columns if 'prognosis' in col.strip()]
    if potential_cols:
        prognosis_col = potential_cols[0]
        print(f"Warning: Using column '{prognosis_col}' as target.")
    else:
        raise ValueError("Target column 'prognosis' not found in dataset.")
else:
    prognosis_col = 'prognosis'

# Drop target column and remove unnamed columns
X = df.drop(columns=[prognosis_col])
X = X.loc[:, ~X.columns.str.contains('^Unnamed')]
y = df[prognosis_col]

# --- Encode target labels ---
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# --- Split data (80:20) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"Training set shape: {X_train.shape}, {y_train.shape}")
print(f"Testing set shape: {X_test.shape}, {y_test.shape}")

# --- Train Random Forest model ---
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- Predictions ---
y_pred = model.predict(X_test)

# --- Accuracy ---
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy on Test Set: {accuracy:.4f}")

# --- Additional Metrics ---
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')
micro_f1 = f1_score(y_test, y_pred, average='micro')
macro_f1 = f1_score(y_test, y_pred, average='macro')

print("\n📊 Additional Evaluation Metrics:")
print(f"Weighted Precision: {precision:.4f}")
print(f"Weighted Recall: {recall:.4f}")
print(f"Weighted F1-Score: {f1:.4f}")
print(f"Macro F1-Score: {macro_f1:.4f}")
print(f"Micro F1-Score: {micro_f1:.4f}")

# --- Classification Report ---
print("\n🧾 Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# --- Confusion Matrix ---
print("\n🔢 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --- Re-train final model on full data ---
print("\nRe-training final model on full dataset before saving...")
final_model = RandomForestClassifier(n_estimators=100, random_state=42)
final_model.fit(X, y_encoded)

# --- Save model ---
with open("model.pkl", "wb") as f:
    pickle.dump((final_model, list(X.columns), le), f)

print("\n🎯 Final Random Forest model trained and saved successfully as model.pkl")
