from preprocessor import X_train_smote, y_train_smote, X_test, y_test

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# 1. INITIALIZE THE MODEL
# ==========================================
print("\nInitializing the Random Forest Classifier...")
# n_estimators=100 creates 100 decision trees
# n_jobs=-1 tells your computer to use all available CPU cores (crucial since SMOTE made the dataset massive)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

# ==========================================
# 2. TRAIN THE MODEL
# ==========================================
print("Training the model on the balanced SMOTE dataset (this may take a minute)...")
rf_model.fit(X_train_smote, y_train_smote)

# ==========================================
# 3. TEST THE MODEL
# ==========================================
print("Making predictions on the unseen test data...")
y_pred = rf_model.predict(X_test)

# ==========================================
# 4. EVALUATE THE RESULTS
# ==========================================
print("\n==========================================")
print("             MODEL EVALUATION             ")
print("==========================================\n")

print("Confusion Matrix:")
# Calculate the confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Detailed Confusion Matrix Breakdown:")
print("-" * 50)
print(f"True Negatives  (Normal transactions approved): {cm[0][0]}")
print(f"False Positives (Normal transactions blocked) : {cm[0][1]}  <-- FALSE ALARMS")
print(f"False Negatives (Fraud transactions approved) : {cm[1][0]}  <-- MISSED FRAUD")
print(f"True Positives  (Fraud transactions blocked)  : {cm[1][1]}  <-- CAUGHT FRAUD")
print("-" * 50)

print("\nClassification Report:")
# This breaks down Precision, Recall, and F1-Score for both Normal (0) and Fraud (1) transactions
print(classification_report(y_test, y_pred))