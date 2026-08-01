import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier 

sex = "M" 

df = pd.read_csv("data/model_data_" + sex + ".csv")
X = df.drop(columns=["Name", "L3_success"])
y = df["L3_success"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
print("Scaling features...")
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set size: {X_train_scaled.shape}, Test set size: {X_test_scaled.shape}")

print("RegLOG")
log_reg = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
log_reg.fit(X_train_scaled, y_train)

y_pred_log = log_reg.predict(X_test_scaled)
y_prob_log = log_reg.predict_proba(X_test_scaled)[:, 1]

print("AUC-ROC :", round(roc_auc_score(y_test, y_prob_log), 4))
print(classification_report(y_test, y_pred_log))


print("Random Forest")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1, class_weight='balanced')
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

print("AUC-ROC :", round(roc_auc_score(y_test, y_prob_rf), 4))
print(classification_report(y_test, y_pred_rf))



print("XGBC")
ratio = len(y_train[y_train==0]) / len(y_train[y_train==1])

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    # scale_pos_weight=ratio,
    random_state=42,
    n_jobs=-1,
    eval_metric='auc'
)
xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)
y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]

print("AUC-ROC :", round(roc_auc_score(y_test, y_prob_xgb), 4))
print("\nRapport de classification :")
print(classification_report(y_test, y_pred_xgb))


print("\n--- Importance des variables (Feature Importance) ---")
feature_importances = pd.DataFrame({
    'Variable': X.columns,
    'Importance': xgb_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print(feature_importances.to_string(index=False))



athlete_test = pd.DataFrame([[22, 83.0, 0.75, 2, 7.79, 0.05, 0.03, 275, 287.5, 1, 1, 0, 0, 1]], columns=X.columns)
proba_success = rf_model.predict_proba(athlete_test)[:, 1][0]
print(proba_success)
# print(f"Probabilité de réussite de ce 3ème essai : {proba_success * 100:.1f}%") 