# -*- coding: utf-8 -*-
"""
Engine Journal Bearings - Visualization & Overfitting Prevention
ROC curves, Confusion Matrices, Cross-Validation, Learning Curves
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, confusion_matrix, roc_curve, auc, 
                             classification_report, precision_recall_curve)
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

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

print("=" * 60)
print("Visualization & Overfitting Prevention Analysis")
print("=" * 60)

# 1. Load and prepare data
print("\n[1] Loading data...")
df = pd.read_csv('combined_bearings_data.csv')
print(f"    Total rows: {len(df)}")

X = df.drop(['Condition'], axis=1)
y = df['Condition']

le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"    Classes: {le.classes_}")

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. Define models (with probability support for ROC)
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),  # Limited depth to prevent overfitting
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42),  # Limited depth
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB()
}

# Store results
results = {}
roc_data = {}

print("\n[2] Training models and collecting predictions...")

for name, model in models.items():
    print(f"    Training {name}...")
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_train_pred = model.predict(X_train_scaled)
    
    # Get probabilities for ROC
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_prob = model.decision_function(X_test_scaled) if hasattr(model, 'decision_function') else y_pred
    
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_pred)
    
    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'cm': confusion_matrix(y_test, y_pred)
    }
    
    # ROC curve data
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    roc_data[name] = {'fpr': fpr, 'tpr': tpr, 'auc': roc_auc}
    
    print(f"        Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | AUC: {roc_auc:.4f}")

# ============================================================
# FIGURE 1: ROC Curves Comparison
# ============================================================
print("\n[3] Creating ROC Curves plot...")
fig, ax = plt.subplots(figsize=(10, 8))

colors = plt.cm.Set1(np.linspace(0, 1, len(models)))

for (name, data), color in zip(roc_data.items(), colors):
    ax.plot(data['fpr'], data['tpr'], color=color, lw=2,
            label=f"{name} (AUC = {data['auc']:.4f})")

ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - All Models Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('roc_curves_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("    -> roc_curves_comparison.png saved")

# ============================================================
# FIGURE 2: Confusion Matrices
# ============================================================
print("\n[4] Creating Confusion Matrices plot...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for idx, (name, data) in enumerate(results.items()):
    cm = data['cm']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=le.classes_, yticklabels=le.classes_)
    axes[idx].set_title(f'{name}\nAcc: {data["test_acc"]:.4f}', fontsize=11, fontweight='bold')
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('Actual')

plt.suptitle('Confusion Matrices - All Models', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("    -> confusion_matrices.png saved")

# ============================================================
# FIGURE 3: Train vs Test Accuracy (Overfitting Check)
# ============================================================
print("\n[5] Creating Train vs Test Accuracy plot...")
fig, ax = plt.subplots(figsize=(12, 6))

model_names = list(results.keys())
train_accs = [results[name]['train_acc'] for name in model_names]
test_accs = [results[name]['test_acc'] for name in model_names]

x = np.arange(len(model_names))
width = 0.35

bars1 = ax.bar(x - width/2, train_accs, width, label='Train Accuracy', color='steelblue')
bars2 = ax.bar(x + width/2, test_accs, width, label='Test Accuracy', color='coral')

ax.set_xlabel('Models', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('Train vs Test Accuracy - Overfitting Detection', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=45, ha='right')
ax.legend()
ax.set_ylim([0, 1.1])

# Add value labels
for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('train_vs_test_accuracy.png', dpi=150, bbox_inches='tight')
plt.close()
print("    -> train_vs_test_accuracy.png saved")

# ============================================================
# FIGURE 4: Cross-Validation Results (Overfitting Prevention)
# ============================================================
print("\n[6] Performing 5-Fold Cross-Validation (Overfitting Prevention)...")

# Use full scaled data for cross-validation
X_full_scaled = scaler.fit_transform(X)

cv_results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"    Cross-validating {name}...")
    scores = cross_val_score(model, X_full_scaled, y_encoded, cv=cv, scoring='accuracy')
    cv_results[name] = {
        'mean': scores.mean(),
        'std': scores.std(),
        'scores': scores
    }
    print(f"        CV Accuracy: {scores.mean():.4f} (+/- {scores.std()*2:.4f})")

# Plot CV results
fig, ax = plt.subplots(figsize=(12, 6))

model_names = list(cv_results.keys())
means = [cv_results[name]['mean'] for name in model_names]
stds = [cv_results[name]['std'] for name in model_names]

bars = ax.bar(model_names, means, yerr=stds, capsize=5, color='teal', alpha=0.8, edgecolor='black')
ax.set_xlabel('Models', fontsize=12)
ax.set_ylabel('Cross-Validation Accuracy', fontsize=12)
ax.set_title('5-Fold Cross-Validation Results (Overfitting Prevention)', fontsize=14, fontweight='bold')
ax.set_ylim([0, 1.1])
ax.set_xticklabels(model_names, rotation=45, ha='right')

for bar, mean, std in zip(bars, means, stds):
    ax.annotate(f'{mean:.4f}\n(+/-{std:.4f})', xy=(bar.get_x() + bar.get_width()/2, mean),
                xytext=(0, 10), textcoords="offset points", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('cross_validation_results.png', dpi=150, bbox_inches='tight')
plt.close()
print("    -> cross_validation_results.png saved")

# ============================================================
# FIGURE 5: Learning Curves (Overfitting Detection)
# ============================================================
print("\n[7] Creating Learning Curves (this may take a while)...")

# Select top 3 models for learning curves
top_models = ['Random Forest', 'Decision Tree', 'Logistic Regression']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

train_sizes = np.linspace(0.1, 1.0, 10)

for idx, name in enumerate(top_models):
    print(f"    Computing learning curve for {name}...")
    model = models[name]
    
    train_sizes_abs, train_scores, test_scores = learning_curve(
        model, X_full_scaled, y_encoded,
        train_sizes=train_sizes, cv=5, n_jobs=-1,
        scoring='accuracy'
    )
    
    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    test_mean = test_scores.mean(axis=1)
    test_std = test_scores.std(axis=1)
    
    axes[idx].fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    axes[idx].fill_between(train_sizes_abs, test_mean - test_std, test_mean + test_std, alpha=0.1, color='orange')
    axes[idx].plot(train_sizes_abs, train_mean, 'o-', color='blue', label='Training Score')
    axes[idx].plot(train_sizes_abs, test_mean, 'o-', color='orange', label='Cross-Validation Score')
    
    axes[idx].set_xlabel('Training Examples')
    axes[idx].set_ylabel('Accuracy')
    axes[idx].set_title(f'{name}\nLearning Curve', fontweight='bold')
    axes[idx].legend(loc='lower right')
    axes[idx].set_ylim([0.7, 1.05])
    axes[idx].grid(True, alpha=0.3)

plt.suptitle('Learning Curves - Overfitting Analysis', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('learning_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("    -> learning_curves.png saved")

# ============================================================
# FIGURE 6: Model Comparison Summary
# ============================================================
print("\n[8] Creating Model Comparison Summary...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# AUC comparison
model_names = list(roc_data.keys())
aucs = [roc_data[name]['auc'] for name in model_names]

colors = ['green' if auc > 0.9 else 'orange' if auc > 0.7 else 'red' for auc in aucs]
bars = axes[0].barh(model_names, aucs, color=colors, alpha=0.8, edgecolor='black')
axes[0].set_xlabel('AUC Score', fontsize=12)
axes[0].set_title('ROC-AUC Comparison', fontsize=12, fontweight='bold')
axes[0].set_xlim([0, 1.1])
axes[0].axvline(x=0.9, color='green', linestyle='--', alpha=0.5, label='Excellent (0.9)')
axes[0].axvline(x=0.7, color='orange', linestyle='--', alpha=0.5, label='Good (0.7)')

for bar, auc_val in zip(bars, aucs):
    axes[0].annotate(f'{auc_val:.4f}', xy=(auc_val, bar.get_y() + bar.get_height()/2),
                     xytext=(5, 0), textcoords="offset points", ha='left', va='center', fontsize=10)

# CV vs Test Accuracy
cv_accs = [cv_results[name]['mean'] for name in model_names]
test_accs = [results[name]['test_acc'] for name in model_names]

x = np.arange(len(model_names))
width = 0.35

axes[1].barh(x - width/2, cv_accs, width, label='CV Accuracy', color='steelblue')
axes[1].barh(x + width/2, test_accs, width, label='Test Accuracy', color='coral')
axes[1].set_xlabel('Accuracy', fontsize=12)
axes[1].set_title('CV vs Test Accuracy', fontsize=12, fontweight='bold')
axes[1].set_yticks(x)
axes[1].set_yticklabels(model_names)
axes[1].legend(loc='lower right')
axes[1].set_xlim([0, 1.1])

plt.suptitle('Model Performance Summary', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('model_comparison_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("    -> model_comparison_summary.png saved")

# ============================================================
# Save Summary Report
# ============================================================
print("\n[9] Saving summary report...")

summary_data = []
for name in model_names:
    summary_data.append({
        'Model': name,
        'Train_Accuracy': results[name]['train_acc'],
        'Test_Accuracy': results[name]['test_acc'],
        'CV_Accuracy_Mean': cv_results[name]['mean'],
        'CV_Accuracy_Std': cv_results[name]['std'],
        'AUC': roc_data[name]['auc'],
        'Overfitting_Gap': results[name]['train_acc'] - results[name]['test_acc']
    })

summary_df = pd.DataFrame(summary_data)
summary_df = summary_df.sort_values('CV_Accuracy_Mean', ascending=False)
summary_df.to_csv('model_validation_summary.csv', index=False)
print("    -> model_validation_summary.csv saved")

# Print summary
print("\n" + "=" * 60)
print("VALIDATION SUMMARY")
print("=" * 60)
print(summary_df.to_string(index=False))

print("\n" + "=" * 60)
print("OVERFITTING ANALYSIS")
print("=" * 60)
for name in model_names:
    gap = results[name]['train_acc'] - results[name]['test_acc']
    status = "OK" if gap < 0.05 else "WARNING" if gap < 0.1 else "OVERFITTING"
    print(f"    {name}: Gap = {gap:.4f} [{status}]")

print("\n" + "=" * 60)
print("FILES SAVED:")
print("=" * 60)
print("    1. roc_curves_comparison.png")
print("    2. confusion_matrices.png")
print("    3. train_vs_test_accuracy.png")
print("    4. cross_validation_results.png")
print("    5. learning_curves.png")
print("    6. model_comparison_summary.png")
print("    7. model_validation_summary.csv")

print("\n[DONE] All visualizations completed!")
