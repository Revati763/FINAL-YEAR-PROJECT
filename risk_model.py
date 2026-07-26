import numpy as np


class RiskScorer:

    def __init__(self, w_routine=0.6, w_data_entry=0.4):
        self.w_routine = w_routine
        self.w_data_entry = w_data_entry

    def score(self, df):

        risk = (
            df["Routine_Work"] * self.w_routine +
            df["Data_Entry_Level"] * self.w_data_entry
        )

        df["Risk_Score"] = np.clip(risk, 0, 100)

        return df