# -*- coding: utf-8 -*-
"""
Engine Journal Bearings - ML Model Comparison
Train simple ML models and save the best one.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

print("=" * 60)
print("Engine Journal Bearings - ML Model Comparison")
print("=" * 60)

# 1. Load data
print("\n[1] Loading data...")
df = pd.read_csv('combined_bearings_data.csv')
print(f"    Total rows: {len(df)}")
print(f"    Columns: {df.columns.tolist()}")

# 2. Data info
print("\n[2] Data info:")
print(f"    Condition distribution:")
print(df['Condition'].value_counts().to_string().replace('\n', '\n    '))

# 3. Prepare Features and Target
print("\n[3] Preparing Features and Target...")
X = df.drop(['Condition'], axis=1)
y = df['Condition']

# Label encoding
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"    Classes: {le.classes_}")

# 4. Train/Test split
print("\n[4] Train/Test split (80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"    Train: {len(X_train)}, Test: {len(X_test)}")

# 5. Scaling
print("\n[5] Feature scaling...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB()
}

# 7. Train and evaluate models
print("\n[6] Training and evaluating models...")
print("-" * 60)

results = []

for name, model in models.items():
    print(f"\n    Training {name}...")
    
    # Train
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Evaluate
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    results.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
        'model_object': model
    })
    
    print(f"    -> Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

# 8. Display results table
print("\n" + "=" * 60)
print("EVALUATION RESULTS")
print("=" * 60)

results_df = pd.DataFrame(results)
results_df_display = results_df[['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score']]
results_df_display = results_df_display.sort_values('Accuracy', ascending=False)
print(results_df_display.to_string(index=False))

# 9. Find best model
best_idx = results_df['Accuracy'].idxmax()
best_model_info = results_df.loc[best_idx]
best_model = best_model_info['model_object']
best_name = best_model_info['Model']

print("\n" + "=" * 60)
print(f"BEST MODEL: {best_name}")
print(f"Accuracy: {best_model_info['Accuracy']:.4f}")
print("=" * 60)

# 10. Save best model
print("\n[7] Saving best model...")

# Save model
joblib.dump(best_model, 'best_model.pkl')
print(f"    -> best_model.pkl saved")

# Save scaler
joblib.dump(scaler, 'scaler.pkl')
print(f"    -> scaler.pkl saved")

# Save label encoder
joblib.dump(le, 'label_encoder.pkl')
print(f"    -> label_encoder.pkl saved")

# Save results to CSV
results_df_display.to_csv('model_comparison_results.csv', index=False)
print(f"    -> model_comparison_results.csv saved")

# 11. Detailed report for best model
print("\n" + "=" * 60)
print(f"{best_name} - Classification Report")
print("=" * 60)
y_pred_best = best_model.predict(X_test_scaled)
print(classification_report(y_test, y_pred_best, target_names=le.classes_))

print("\n[DONE] All tasks completed successfully!")
print(f"   Best model ({best_name}) saved to 'best_model.pkl'")
