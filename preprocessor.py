import pandas as pd
import collections
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


# 1. Load the dataset
# Ensure the 'creditcard.csv' dataset is in your working directory
df = pd.read_csv('creditcard.csv')

# Optional: Inspect the raw data for 'Time' and 'Amount'
print("--- Original Data Summary ---")
print(df[['Time', 'Amount']].describe())
print("\n")

# 2. Initialize the RobustScaler
rob_scaler = RobustScaler()

# 3. Scale the 'Time' and 'Amount' columns
# scikit-learn requires 2D arrays, so we use .values.reshape(-1,1) to format the single columns
scaled_amount = rob_scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
scaled_time = rob_scaler.fit_transform(df['Time'].values.reshape(-1, 1))

# 4. Remove the original, unscaled columns from the dataframe
df.drop(['Time', 'Amount'], axis=1, inplace=True)

# 5. Insert the newly scaled columns back into the dataframe 
# We place them at the beginning (index 0 and 1) for clean organization
df.insert(0, 'scaled_amount', scaled_amount)
df.insert(1, 'scaled_time', scaled_time)

# 6. Verify the transformations
print("--- Preprocessed Data Head ---")
print(df.head())

# 7. Separate the features (X) from the target label (y)
# 'Class' is our target variable (0 = Normal, 1 = Fraud)
X = df.drop('Class', axis=1)
y = df['Class']

print("\nPreprocessing complete. Features (X) and Target (y) are ready for splitting and balancing.")

# ==========================================
# 8. SPLITTING & BALANCING (SMOTE)
# ==========================================
print("Splitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Original Training Target Distribution: {collections.Counter(y_train)}")

print("Applying SMOTE to balance the training data...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"SMOTE Training Target Distribution: {collections.Counter(y_train_smote)}")
print("SMOTE balancing complete! Data is ready for modeling.")