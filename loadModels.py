import pandas as pd
import joblib

model_deadlift = joblib.load("models/model_deadlift_M.joblib")


# Bias sur certains athlètes dont on a bcp de données


colonnes_entrainement = [
    "Age", "BodyweightKg", "RatioGoodlift", "NbGoodlift", "Intensity",
    "RelativeJump1", "RelativeJump2", "L1_abs", "L2_abs",
    "L1_success", "L2_success", "L2_BW_Ratio", "Jump_Evolution", 
    "Opener_Fatigue_Proxy", "Reliability_Under_Pressure", "Prior_Subtotal_BW_Ratio"
]

athlete_data = pd.DataFrame([[
    21, 68.0, 0.85, 2, 3.2,     # Age, BW, Ratio, NbGood, Intensity
    0.08, 0.05, 200, 215,       # RelJump1, RelJump2, L1_abs, L2_abs
    1, 1, 3.16, 0.625,          # L1_succ, L2_succ, L2_BW, Jump_Evol
    12.5, 0.85, 4.2             # Opener_Fatigue, Rel_Under_Press, Prior_Sub_BW
]], columns=colonnes_entrainement)

proba_reussite = model_deadlift.predict_proba(athlete_data)[:, 1][0]
print(f"Probabilité de réussite au Deadlift : {proba_reussite * 100:.1f}%")