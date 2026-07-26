import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score


class ResiliencyPredictor:

    def __init__(self):

        self.features = [
            "Critical_Thinking",
            "Complex_Problem_Solving",
            "Emotional_Intelligence",
            "Creativity",
            "Social_Perceptiveness",
            "Adaptability",
            "AI_Tool_Proficiency"
        ]

        self.model = RandomForestRegressor(
            n_estimators=200,
            random_state=42
        )

        self.scaler = StandardScaler()

        os.makedirs("models", exist_ok=True)

    def train(self, df):

        # Create synthetic resiliency score
        df["Resiliency_Score"] = (
            df[self.features].mean(axis=1)
            + np.random.normal(0, 5, len(df))
        )

        df["Resiliency_Score"] = np.clip(df["Resiliency_Score"], 0, 100)

        X = df[self.features]
        y = df["Resiliency_Score"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train)

        preds = self.model.predict(X_test_scaled)

        r2 = r2_score(y_test, preds)
        print(f"Model R2 Score: {round(r2, 3)}")

        # Save model
        joblib.dump(self.model, "models/resiliency_rf_model.pkl")
        joblib.dump(self.scaler, "models/scaler.pkl")

        # Predict for full dataset
        df_scaled = self.scaler.transform(X)
        df["Resiliency_Score"] = self.model.predict(df_scaled)

        return df