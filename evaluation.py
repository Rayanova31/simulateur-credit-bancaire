import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

# 1. Chargement des données
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/credit.csv"
df = pd.read_csv(url)
y = df['default']  # 1 = Bon payeur, 2 = Défaut de paiement

# ==========================================================
# VERSION 1 : Modèle naïf (3 critères numériques uniquement)
# ==========================================================
X_v1 = df[['age', 'amount', 'months_loan_duration']]
X_train_1, X_test_1, y_train_1, y_test_1 = train_test_split(
    X_v1, y, test_size=0.2, random_state=42, stratify=y
)

modele_v1 = RandomForestClassifier(random_state=42)
modele_v1.fit(X_train_1, y_train_1)

pred_v1 = modele_v1.predict(X_test_1)
proba_v1 = modele_v1.predict_proba(X_test_1)[:, 1]

print("=== V1 : MODÈLE NAÏF (3 variables) ===")
print(f"Accuracy           : {accuracy_score(y_test_1, pred_v1):.2%}")
print(f"Recall (défaut)    : {recall_score(y_test_1, pred_v1, pos_label=2):.2%}")
print(f"Precision (défaut) : {precision_score(y_test_1, pred_v1, pos_label=2):.2%}")
print(f"ROC-AUC            : {roc_auc_score(y_test_1, proba_v1):.3f}\n")

# ==========================================================
# VERSION 2 : Modèle bancaire (Toutes les variables + Seuil 35%)
# ==========================================================
# get_dummies transforme les colonnes texte en 0 et 1 (20 colonnes -> ~48 colonnes)
X_v2 = pd.get_dummies(df.drop(columns=['default']), drop_first=True)

X_train_2, X_test_2, y_train_2, y_test_2 = train_test_split(
    X_v2, y, test_size=0.2, random_state=42, stratify=y
)

# class_weight='balanced' pénalise davantage les erreurs sur les mauvais payeurs
modele_v2 = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
modele_v2.fit(X_train_2, y_train_2)

# On récupère le % de risque et on refuse dès que le risque dépasse 35 %
proba_v2 = modele_v2.predict_proba(X_test_2)[:, 1]
pred_v2 = np.where(proba_v2 >= 0.35, 2, 1)

print("=== V2 : MODÈLE COMPLET (Toutes variables + Seuil risque 35%) ===")
print(f"Accuracy           : {accuracy_score(y_test_2, pred_v2):.2%}")
print(f"Recall (défaut)    : {recall_score(y_test_2, pred_v2, pos_label=2):.2%}")
print(f"Precision (défaut) : {precision_score(y_test_2, pred_v2, pos_label=2):.2%}")
print(f"ROC-AUC            : {roc_auc_score(y_test_2, proba_v2):.3f}")