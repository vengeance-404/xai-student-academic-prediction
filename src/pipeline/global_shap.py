
import os
import sys
import logging
import pickle
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from src.exception import CustomException
from src.logger import logging


class GlobalShapExplainer:

    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")
        self.preprocessor_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )
        self.test_data_path = os.path.join("artifacts", "test.csv")

        self.feature_names = [
            "study_hours",
            "attendance",
            "sleep_hours",
            "internet_usage",
            "assignments_completed",
            "previous_score"
        ]

    def generate_global_explanation(self):

        try:
            logging.info("Starting Global SHAP Explanation")

            # 1. Load trained model
            with open(self.model_path, "rb") as file:
                model = pickle.load(file)

            # 2. Load preprocessor
            with open(self.preprocessor_path, "rb") as file:
                preprocessor = pickle.load(file)

            # 3. Load test dataset
            test_df = pd.read_csv(self.test_data_path)

            # 4. Separate input features and target
            X_test = test_df[self.feature_names]

            # 5. Transform test data
            X_test_scaled = preprocessor.transform(X_test)

            # 6. Convert transformed data into DataFrame
            X_test_scaled = pd.DataFrame(
                X_test_scaled,
                columns=self.feature_names
            )

            # 7. Create SHAP TreeExplainer
            explainer = shap.TreeExplainer(model)

            # 8. Calculate SHAP values
            shap_values = explainer.shap_values(X_test_scaled)

            # 9. Extract SHAP values for class 1 (Placed)
            if isinstance(shap_values, list):
                values = shap_values[1]

            elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
                values = shap_values[:, :, 1]

            else:
                values = shap_values

            # 10. Calculate global feature importance
            importance_df = pd.DataFrame({
                "Feature": self.feature_names,
                "Mean Absolute SHAP": np.abs(values).mean(axis=0)
            })

            importance_df = importance_df.sort_values(
                by="Mean Absolute SHAP",
                ascending=False
            ).reset_index(drop=True)

            # 11. Save global SHAP importance as CSV
            csv_path = os.path.join(
                "artifacts",
                "global_shap_importance.csv"
            )

            importance_df.to_csv(csv_path, index=False)

            logging.info(
                "Global SHAP importance CSV saved successfully"
            )

            # 12. Generate SHAP bar plot
            plt.figure(figsize=(10, 6))

            shap.summary_plot(
                values,
                X_test_scaled,
                feature_names=self.feature_names,
                plot_type="bar",
                show=False
            )

            plt.title("Global SHAP Feature Importance")
            plt.tight_layout()

            bar_plot_path = os.path.join(
                "artifacts",
                "shap_feature_importance.png"
            )

            plt.savefig(
                bar_plot_path,
                bbox_inches="tight"
            )

            plt.close()

            # 13. Generate SHAP summary (beeswarm) plot
            plt.figure(figsize=(10, 6))

            shap.summary_plot(
                values,
                X_test_scaled,
                feature_names=self.feature_names,
                show=False
            )

            plt.title("SHAP Summary Plot")
            plt.tight_layout()

            summary_plot_path = os.path.join(
                "artifacts",
                "shap_summary.png"
            )

            plt.savefig(
                summary_plot_path,
                bbox_inches="tight"
            )

            plt.close()

            logging.info(
                "Global SHAP visualizations generated successfully"
            )

            print("\nGlobal SHAP Feature Importance:")
            print(importance_df.to_string(index=False))

            print("\nVisualizations and CSV saved successfully!")
            print("1. artifacts/shap_feature_importance.png")
            print("2. artifacts/shap_summary.png")
            print("3. artifacts/global_shap_importance.csv")

            return importance_df

        except Exception as e:
            logging.error("Error in Global SHAP Explanation")
            raise CustomException(e, sys)


if __name__ == "__main__":

    try:
        explainer = GlobalShapExplainer()
        explainer.generate_global_explanation()

    except Exception as e:
        print(e)
