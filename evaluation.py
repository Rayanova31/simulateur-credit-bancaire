import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, classification_report

# 1. Chargement des données
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/credit.csv"
df = pd.read_csv(url)

X = df[['age', 'amount', 'months_loan_duration']]
y = df['default']  # 1 = Bon payeur, 2 = Défaut de paiement

# 2. Séparation Entraînement (80 %) / Test (20 %)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Entraînement uniquement sur les données d'apprentissage
modele = RandomForestClassifier(random_state=42)
modele.fit(X_train, y_train)

# 4. Évaluation sur les 20 % de clients jamais vus
y_pred = modele.predict(X_test)
y_proba = modele.predict_proba(X_test)[:, 1]  # Probabilité de défaut (classe 2)

print(f"Accuracy           : {accuracy_score(y_test, y_pred):.2%}")
print(f"Precision (défaut) : {precision_score(y_test, y_pred, pos_label=2):.2%}")
print(f"Recall (défaut)    : {recall_score(y_test, y_pred, pos_label=2):.2%}")
print(f"ROC-AUC            : {roc_auc_score(y_test, y_proba):.3f}")
print("\n--- Rapport détaillé ---")
print(classification_report(y_test, y_pred))