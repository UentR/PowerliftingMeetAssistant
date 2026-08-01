import numpy as np
import pandas as pd
import joblib

class Lifter:
    def __init__(self, name, age, weight):
        self.name = name
        self.age = age
        self.weight = weight
        self.lifts = {"Squat": [], "Bench": [], "Deadlift": []}
        self.newLift = 0
        self.subTotal = 0
        self.__current_lift = "Squat"
    
    def set_new_attempt(self, weight):
        self.newLift = weight
    
    def lift_successfull(self):
        self.lifts[self.__current_lift].append(self.newLift)
    
    def lift_failed(self):
        self.lifts[self.__current_lift].append(-self.newLift)
    
    def next_lift(self):
        self.subTotal += np.max(self.current_lift)
        if self.__current_lift == "Squat":
            self.__current_lift = "Bench"
        elif self.__current_lift == "Bench":
            self.__current_lift = "Deadlift"

    @property
    def current_lift(self):
        return self.lifts[self.__current_lift]

    def get_data(self):
        nbGood = np.sum([1 for lift in self.current_lift if lift > 0])
        intensity = self.newLift / self.weight
        relJump1 = (np.abs(self.current_lift[1]) - np.abs(self.current_lift[0])) / np.abs(self.current_lift[0])
        relJump2 = (np.abs(self.newLift) - np.abs(self.current_lift[1])) / np.abs(self.current_lift[1])
        L1_abs = np.abs(self.current_lift[0])
        L2_abs = np.abs(self.current_lift[1])
        L1_success = 1 if self.current_lift[0] > 0 else 0
        L2_success = 1 if self.current_lift[1] > 0 else 0
        L2_BW_Ratio = L2_abs / self.weight
        jump_evolution = relJump2 / (relJump1 + 0.001)
        opener_fatigue_proxy = L1_success / (relJump1 + 0.001)
        reliability_under_pressure = (nbGood / 2) * L2_success
        subtotal_BW_ratio = self.subTotal / self.weight
        data = {
            "Age": self.age,
            "BodyweightKg": self.weight,
            "RatioGoodlift": nbGood / 2,
            "NbGoodlift": nbGood,
            "Intensity": intensity,
            "RelativeJump1": relJump1,
            "RelativeJump2": relJump2,
            "L1_abs": L1_abs,
            "L2_abs": L2_abs,
            "L1_success": L1_success,
            "L2_success": L2_success,
            "L2_BW_Ratio": L2_BW_Ratio,
            "Jump_Evolution": jump_evolution,
            "Opener_Fatigue_Proxy": opener_fatigue_proxy,
            "Reliability_Under_Pressure": reliability_under_pressure,
            "Prior_Subtotal_BW_Ratio": subtotal_BW_ratio
        }
        return pd.DataFrame([data])


model = joblib.load("models/model_deadlift_M.joblib")


Me = Lifter("Quentin Riggi", 20, 63.4)

Me.set_new_attempt(150)
Me.lift_successfull()
Me.set_new_attempt(157.5)
Me.lift_failed()
Me.set_new_attempt(157.5)
Me.lift_successfull()
Me.next_lift()

Me.set_new_attempt(100)
Me.lift_successfull()
Me.set_new_attempt(110)
Me.lift_failed()
Me.set_new_attempt(110)
Me.lift_failed()
Me.next_lift()

Me.set_new_attempt(195)
Me.lift_successfull()
Me.set_new_attempt(207.5)
Me.lift_successfull()
Me.set_new_attempt(220)
data = Me.get_data()
print(data)

proba_reussite = model.predict_proba(data)[:, 1][0]
print(f"Probabilité de réussite au Deadlift : {proba_reussite * 100:.1f}%")
