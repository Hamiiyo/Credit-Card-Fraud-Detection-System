# Credit-Card-Fraud-Detection-System
This project operates on a highly imbalanced dataset where fraud accounts for only 0.172% of all activity, this system utilizes data scaling, synthetic minority over-sampling (SMOTE), and a Random Forest classifier to successfully isolate malicious transactions while minimizing false alarms for legitimate users.

## Dataset Attribution
The data used in this project is the Credit Card Fraud Detection dataset, originally collected and analyzed during a research collaboration of Worldline and the Machine Learning Group (http://mlg.ulb.ac.be) of ULB (Université Libre de Bruxelles).

Source: Kaggle: Credit Card Fraud Detection 
Download dataset here: https://www.kaggle.com/datasets/dhrubangtalukdar/cybersecurity-threat-detection-dataset

Description: Contains transactions made by European cardholders in September 2013. It presents 492 frauds out of 284,807 transactions over two days.

## Project Architecture
This detection system is separated into two modular Python scripts to ensure clean data processing and prevent data leakage:

1. preprocessor.py (Data Engineering & Balancing)
Data Scaling: Utilizes RobustScaler to standardize the Time and Amount features, ensuring extreme transaction outliers do not skew the model's learning phase[cite: 4].

Safe Splitting: Splits the dataset into an 80/20 train-test split using stratify=y to maintain the precise 0.172% fraud ratio in both sets before any manipulation occurs[cite: 4].

SMOTE Balancing: Addresses the extreme class imbalance by applying the Synthetic Minority Over-sampling Technique (SMOTE) strictly to the training data, synthesizing a perfectly balanced 50/50 dataset for the model to learn from without corrupting the test environment[cite: 4].

2. model_trainer.py (Model Training & Evaluation)
Classification Algorithm: Implements a RandomForestClassifier utilizing 100 decision trees (n_estimators=100) and parallel processing (n_jobs=-1) to efficiently handle the massive, synthetically balanced training data[cite: 3].

Detection Evaluation: Evaluates the model against the untouched 20% test data[cite: 3].

Custom Reporting: Generates a detailed, annotated Confusion Matrix and Classification Report specifically tailored for threat detection, breaking down True Positives (Caught Fraud), False Positives (False Alarms), and False Negatives (Missed Fraud)[cite: 3].

## Requirements
To run this project locally, ensure you have Python installed along with the following libraries:

``` Bash
pip install pandas scikit-learn imbalanced-learn
```

## Usage
Clone this repository to your local machine.

Download the creditcard.csv dataset from the Kaggle link provided above and place it in the root directory of the project.

Run the model training script. (The preprocessing steps will automatically execute upon import).

``` Bash
python model_trainer.py
```

## Interpreting the Results
Standard accuracy metrics are ineffective for this dataset. Instead, the model is evaluated on its ability to balance Precision and Recall:

Recall (Catch Rate): How much of the actual fraud the system successfully blocked.

Precision (False Alarm Rate): How often a flagged transaction was actually fraudulent, minimizing the disruption of legitimate customer activity.
