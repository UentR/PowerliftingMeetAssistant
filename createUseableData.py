import pandas as pd
import numpy as np
from sys import getsizeof

def size(obj):
    return getsizeof(obj) / (1024 * 1024)

df = pd.read_csv("data/cleaned_data.csv")

df['Date'] = pd.to_datetime(df['Date'])
df.sort_values(by=['Name', 'Date'], inplace=True)

def process_lift(df_source, lift_name, one_hot_flags):
    c1, c2, c3 = f"{lift_name}1Kg", f"{lift_name}2Kg", f"{lift_name}3Kg"
    
    df_lift = df_source[['Name', 'Age', 'BodyweightKg', 'Sex', 'Date', c1, c2, c3]].copy()
    
    df_lift['L1_abs'] = df_lift[c1].abs()
    df_lift['L2_abs'] = df_lift[c2].abs()
    df_lift['L3_abs'] = df_lift[c3].abs()
    
    df_lift['L1_success'] = (df_lift[c1] > 0).astype(int)
    df_lift['L2_success'] = (df_lift[c2] > 0).astype(int)
    df_lift['L3_success'] = (df_lift[c3] > 0).astype(int)
    
    df_lift['Meet_Attempts'] = df_lift[[c1, c2, c3]].notna().sum(axis=1)
    df_lift['Meet_Successes'] = df_lift['L1_success'] + df_lift['L2_success'] + df_lift['L3_success']
    
    df_lift['Cum_Attempts'] = df_lift.groupby('Name')['Meet_Attempts'].cumsum() - df_lift['Meet_Attempts']
    df_lift['Cum_Successes'] = df_lift.groupby('Name')['Meet_Successes'].cumsum() - df_lift['Meet_Successes']
    
    df_lift['RatioGoodlift'] = np.where(
        df_lift['Cum_Attempts'] > 0,
        df_lift['Cum_Successes'] / df_lift['Cum_Attempts'],
        np.nan
    )
    
    df_lift['NbGoodlift'] = df_lift['L1_success'] + df_lift['L2_success']
    
    df_lift['RelativeJump1'] = np.where(
        df_lift['L1_abs'] > 0,
        (df_lift['L2_abs'] - df_lift['L1_abs']) / df_lift['L1_abs'],
        np.nan
    )
    df_lift['RelativeJump2'] = np.where(
        df_lift['L2_abs'] > 0,
        (df_lift['L3_abs'] - df_lift['L2_abs']) / df_lift['L2_abs'],
        np.nan
    )
    
    df_lift['L2_BW_Ratio'] = df_lift['L2_abs'] / df_lift['BodyweightKg']
    df_lift['Jump_Evolution'] = df_lift['RelativeJump2'] / (df_lift['RelativeJump1'] + 0.001)
    df_lift['Opener_Fatigue_Proxy'] = df_lift['L1_success'] / (df_lift['RelativeJump1'] + 0.001)
    df_lift['Reliability_Under_Pressure'] = df_lift['RatioGoodlift'] * df_lift['L2_success']
    df_lift['Intensity'] = df_lift['L3_abs'] / df_lift['BodyweightKg']
    
    df_lift['Squat'], df_lift['Bench'], df_lift['Deadlift'] = one_hot_flags
    
    if lift_name == "Squat":
        df_lift['Prior_Subtotal_BW_Ratio'] = 0.0
    elif lift_name == "Bench":
        # Meilleur Squat validé (clip(lower=0) ignore les échecs)
        squat_max = df_source[['Squat1Kg', 'Squat2Kg', 'Squat3Kg']].clip(lower=0).max(axis=1)
        df_lift['Prior_Subtotal_BW_Ratio'] = squat_max / df_lift['BodyweightKg']
    elif lift_name == "Deadlift":
        # Meilleur Squat validé + Meilleur Bench validé
        squat_max = df_source[['Squat1Kg', 'Squat2Kg', 'Squat3Kg']].clip(lower=0).max(axis=1)
        bench_max = df_source[['Bench1Kg', 'Bench2Kg', 'Bench3Kg']].clip(lower=0).max(axis=1)
        df_lift['Prior_Subtotal_BW_Ratio'] = (squat_max + bench_max) / df_lift['BodyweightKg']
    
    df_lift['Prior_Subtotal_BW_Ratio'] = df_lift['Prior_Subtotal_BW_Ratio'].fillna(0)
    
    final_cols = [
        "Name", "Age", "BodyweightKg",
        "RatioGoodlift", "NbGoodlift", "Intensity",
        "RelativeJump1", "RelativeJump2", "L1_abs", "L2_abs",
        "L1_success", "L2_success",
        "L2_BW_Ratio", "Jump_Evolution", "Opener_Fatigue_Proxy", "Reliability_Under_Pressure",
        "Prior_Subtotal_BW_Ratio",
        "Squat", "Bench", "Deadlift", "L3_success"
    ]
    
    return df_lift[final_cols]

def build_dataset(df_source):
    df_squat = process_lift(df_source, "Squat", (1, 0, 0))
    df_bench = process_lift(df_source, "Bench", (0, 1, 0))
    df_deadlift = process_lift(df_source, "Deadlift", (0, 0, 1))
    
    df_final = pd.concat([df_squat, df_bench, df_deadlift], ignore_index=True)
    df_final.dropna(inplace=True)
    
    return df_final


df_M_source = df[df['Sex'] == 'M']
df_F_source = df[df['Sex'] == 'F']

print("Men")
df_Data_M = build_dataset(df_M_source)

print(f"{size(df_Data_M)}MB, {df_Data_M.shape=}")

print("Women")
df_Data_F = build_dataset(df_F_source)
print(f"{size(df_Data_F)}MB, {df_Data_F.shape=}")


df_Data_M.to_csv("data/model_data_M.csv", index=False)
df_Data_F.to_csv("data/model_data_F.csv", index=False)


