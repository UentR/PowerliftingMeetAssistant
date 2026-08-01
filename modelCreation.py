import pandas as pd
import joblib
from xgboost import XGBClassifier 

contraintes = {
    'Intensity': -1,       # Plus c'est lourd, moins on a de chances
    'RelativeJump2': -1,   # Plus le saut est grand, moins on a de chances
    'Jump_Evolution': -1   # Plus on est agressif par rapport au saut, moins on a de chances
}

for sex in ["M", "F"]:
    df = pd.read_csv("data/model_data_" + sex + ".csv")

    lifts = ["Squat", "Bench", "Deadlift"]

    for lift_name in lifts:
        df_lift = df[df[lift_name] == 1].copy()
        
        X = df_lift.drop(columns=["Name", "L3_success", "Squat", "Bench", "Deadlift"])
        y = df_lift["L3_success"]
        
        xgb_model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1,
            eval_metric='auc',
            monotone_constraints=contraintes
        )
        
        xgb_model.fit(X, y)
        
        filename = f"models/model_{lift_name.lower()}_{sex}.joblib"
        joblib.dump(xgb_model, filename)
        print(f"-> Modèle sauvegardé sous : {filename}\n")
