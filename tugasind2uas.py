# ======================================================
# IMPORT LIBRARY
# ======================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree
)

from sklearn.naive_bayes import GaussianNB

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ======================================================
# LOAD DATASET
# ======================================================
df = pd.read_csv('flood.csv')

# ======================================================
# MEMBUAT TARGET KLASIFIKASI
# ======================================================
df['Flood_Class'] = np.where(
    df['FloodProbability'] >= 0.5,
    1,
    0
)

# ======================================================
# INFORMASI DATASET
# ======================================================
print("=== INFORMASI DATASET ===")
print(df.info())

print("\nJumlah Baris :", df.shape[0])
print("Jumlah Atribut :", df.shape[1])

# ======================================================
# MISSING VALUE
# ======================================================
print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

df.dropna(inplace=True)

print("\nJumlah Data Setelah Drop Missing Value :",
      len(df))

# ======================================================
# FEATURE ENGINEERING
# ======================================================
print("\n=== FEATURE ENGINEERING ===")

df['Infrastructure_Neglect_Score'] = (
    df['DamsQuality']
    + df['Siltation']
    + df['DeterioratingInfrastructure']
)

print("Fitur baru berhasil dibuat")

# ======================================================
# FITUR DAN TARGET
# ======================================================
X = df.drop('Flood_Class', axis=1)
y = df['Flood_Class']

# ======================================================
# Z-SCORE SCALING
# ======================================================
print("\n=== Z-SCORE SCALING ===")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Transformasi berhasil")

# ======================================================
# DATA SPLITTING
# ======================================================
print("\n=== DATA SPLITTING ===")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

print("Jumlah Training :", X_train.shape[0])
print("Jumlah Testing  :", X_test.shape[0])

# ======================================================
# DECISION TREE BASELINE
# ======================================================
print("\n=== TRAINING DECISION TREE ===")

dt_model = DecisionTreeClassifier(
    random_state=42
)

dt_model.fit(X_train, y_train)

print("Training Decision Tree selesai")

# ======================================================
# NAIVE BAYES
# ======================================================
print("\n=== TRAINING NAIVE BAYES ===")

nb_model = GaussianNB()

nb_model.fit(X_train, y_train)

print("Training Naive Bayes selesai")

# ======================================================
# PREDIKSI BASELINE
# ======================================================
y_pred_dt = dt_model.predict(X_test)

y_pred_nb = nb_model.predict(X_test)

# ======================================================
# HYPERPARAMETER TUNING
# ======================================================
print("\n=== HYPERPARAMETER TUNING ===")

param_grid = {
    'max_depth': [3, 5, 10, 15],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'criterion': ['gini', 'entropy']
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_dt = grid_search.best_estimator_

print("\nBest Parameter :")
print(grid_search.best_params_)

print("\nBest CV Score :")
print(round(grid_search.best_score_, 4))

# ======================================================
# RANDOM FOREST
# ======================================================
print("\n=== TRAINING RANDOM FOREST ===")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

print("Training Random Forest selesai")

# ======================================================
# PREDIKSI MODEL
# ======================================================
y_pred_dt_tuned = best_dt.predict(X_test)

y_pred_rf = rf_model.predict(X_test)

# ======================================================
# FUNGSI EVALUASI
# ======================================================
def evaluate_model(name, y_true, y_pred):

    print(f"\n===== {name} =====")

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print("Accuracy :", round(acc,4))
    print("Precision:", round(prec,4))
    print("Recall   :", round(rec,4))
    print("F1 Score :", round(f1,4))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report")
    print(classification_report(y_true, y_pred))

    return acc, prec, rec, f1

# ======================================================
# EVALUASI MODEL
# ======================================================
dt_acc, dt_prec, dt_rec, dt_f1 = evaluate_model(
    "Decision Tree Baseline",
    y_test,
    y_pred_dt
)

nb_acc, nb_prec, nb_rec, nb_f1 = evaluate_model(
    "Naive Bayes",
    y_test,
    y_pred_nb
)

tuned_acc, tuned_prec, tuned_rec, tuned_f1 = evaluate_model(
    "Decision Tree Tuned",
    y_test,
    y_pred_dt_tuned
)

rf_acc, rf_prec, rf_rec, rf_f1 = evaluate_model(
    "Random Forest",
    y_test,
    y_pred_rf
)

# ======================================================
# OVERFITTING CHECK
# ======================================================
print("\n=== OVERFITTING CHECK ===")

models = {
    "Decision Tree Baseline": dt_model,
    "Decision Tree Tuned": best_dt,
    "Random Forest": rf_model
}

for name, model in models.items():

    train_score = model.score(
        X_train,
        y_train
    )

    test_score = model.score(
        X_test,
        y_test
    )

    print(f"\n{name}")
    print("Training Accuracy :", round(train_score,4))
    print("Testing Accuracy  :", round(test_score,4))

# ======================================================
# TABEL PERBANDINGAN MODEL
# ======================================================
comparison = pd.DataFrame({

    'Model': [
        'Decision Tree Baseline',
        'Naive Bayes',
        'Decision Tree Tuned',
        'Random Forest'
    ],

    'Accuracy': [
        dt_acc,
        nb_acc,
        tuned_acc,
        rf_acc
    ],

    'Precision': [
        dt_prec,
        nb_prec,
        tuned_prec,
        rf_prec
    ],

    'Recall': [
        dt_rec,
        nb_rec,
        tuned_rec,
        rf_rec
    ],

    'F1 Score': [
        dt_f1,
        nb_f1,
        tuned_f1,
        rf_f1
    ]
})

print("\n=== PERBANDINGAN MODEL ===")
print(comparison)

# ======================================================
# VISUALISASI DISTRIBUSI KELAS
# ======================================================
plt.figure(figsize=(6,5))

sns.countplot(
    x='Flood_Class',
    data=df
)

plt.title('Distribusi Flood Class')

plt.show()

# ======================================================
# HEATMAP KORELASI
# ======================================================
plt.figure(figsize=(12,8))

corr = df.corr(numeric_only=True)

sns.heatmap(
    corr,
    cmap='coolwarm'
)

plt.title('Heatmap Korelasi')

plt.show()

# ======================================================
# VISUALISASI DECISION TREE
# ======================================================
plt.figure(figsize=(30,15))

plot_tree(
    best_dt,
    feature_names=X.columns,
    class_names=[
        'Tidak Banjir',
        'Banjir'
    ],
    filled=True,
    rounded=True,
    fontsize=10,
    max_depth=2
)

plt.title(
    "Decision Tree Tuned",
    fontsize=18
)

plt.show()

# ======================================================
# CONFUSION MATRIX RANDOM FOREST
# ======================================================
cm = confusion_matrix(
    y_test,
    y_pred_rf
)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title(
    'Confusion Matrix Random Forest'
)

plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.show()

# ======================================================
# GRAFIK PERBANDINGAN ACCURACY
# ======================================================
plt.figure(figsize=(8,5))

plt.bar(
    comparison['Model'],
    comparison['Accuracy']
)

plt.title(
    'Perbandingan Accuracy Model'
)

plt.ylabel('Accuracy')

plt.xticks(rotation=20)

plt.show()

# ======================================================
# MODEL TERBAIK
# ======================================================
best_model = comparison.loc[
    comparison['Accuracy'].idxmax()
]

print("\n=== MODEL TERBAIK ===")
print(best_model)