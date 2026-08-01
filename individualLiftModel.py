import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier 
from sklearn.ensemble import RandomForestClassifier

sex = "M" 
df = pd.read_csv("data/model_data_" + sex + ".csv")


lifts = ["Squat", "Bench", "Deadlift"]

trained_models = {}

contraintes = {
    'Intensity': -1,       # Plus c'est lourd, moins on a de chances
    'RelativeJump2': -1,   # Plus le saut est grand, moins on a de chances
    'Jump_Evolution': -1   # Plus on est agressif par rapport au saut 1, moins on a de chances
}

for lift_name in lifts:
    # print(f"\n{'='*40}")
    # print(f"ENTRAÎNEMENT DU MODÈLE : {lift_name.upper()}")
    # print(f"{'='*40}")
    
    df_lift = df[df[lift_name] == 1].copy()
    
    X = df_lift.drop(columns=["Name", "L3_success", "Squat", "Bench", "Deadlift"])
    y = df_lift["L3_success"]
    # print(X.columns)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    
    ratio = len(y_train[y_train==0]) / len(y_train[y_train==1])
    
    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        # scale_pos_weight=ratio,
        random_state=42,
        n_jobs=-1,
        eval_metric='auc',
        monotone_constraints=contraintes
    )
    
    rf_model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1, class_weight='balanced')
    
    xgb_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)
    
    trained_models[lift_name] = xgb_model
    
    y_pred_xgb = xgb_model.predict(X_test)
    y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]
    
    y_pred_rf = rf_model.predict(X_test)
    y_prob_rf = rf_model.predict_proba(X_test)[:, 1]
    
    auc_score_xgb = roc_auc_score(y_test, y_prob_xgb)
    auc_score_rf = roc_auc_score(y_test, y_prob_rf)
    
    print(f"AUC-ROC XGB {lift_name} : {round(auc_score_xgb, 4)}")
    print(f"AUC-ROC RF {lift_name} : {round(auc_score_rf, 4)}\n")
    # print(classification_report(y_test, y_pred_xgb))
    
    
    # feature_importances = pd.DataFrame({
    #     'Variable': X.columns,
    #     'Importance': xgb_model.feature_importances_
    # }).sort_values(by='Importance', ascending=False)
    
    # print(f"--- Top 5 Variables ({lift_name}) ---")
    # print(feature_importances.head(5).to_string(index=False))

# print("\n--- Test d'Inférence ---")
# athlete_test = pd.DataFrame([[22, 83.0, 0.75, 2, 0.05, 0.03, 275, 287.5]], columns=X.columns)
# proba_dl = trained_models['Deadlift'].predict_proba(athlete_test)[:, 1][0]
# print(f"Probabilité de réussite au Deadlift : {proba_dl * 100:.1f}%")