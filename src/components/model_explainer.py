
import os
import sys
import numpy as np
import pandas as pd
import shap

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object


class ModelExplainer:

    def __init__(self):

        self.model_path = os.path.join(
            "artifacts", "model.pkl"
        )

        self.preprocessor_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )

        self.feature_names = [
            "study_hours",
            "attendance",
            "sleep_hours",
            "internet_usage",
            "assignments_completed",
            "previous_score"
        ]

    def explain_prediction(self, student_data):

        try:

            logging.info("Starting model explanation")

            # 1. Validate input
            if not isinstance(student_data, pd.DataFrame):
                raise TypeError(
                    "Input must be a pandas DataFrame"
                )

            missing_features = [
                col for col in self.feature_names
                if col not in student_data.columns
            ]

            if missing_features:
                raise ValueError(
                    f"Missing features: {missing_features}"
                )

            student_data = student_data[
                self.feature_names
            ]

            # 2. Load model and preprocessor
            model = load_object(self.model_path)

            preprocessor = load_object(
                self.preprocessor_path
            )

            # 3. Transform input data
            scaled_data = preprocessor.transform(
                student_data
            )

            scaled_df = pd.DataFrame(
                scaled_data,
                columns=self.feature_names
            )

            # 4. Create SHAP TreeExplainer
            explainer = shap.TreeExplainer(model)

            shap_values = explainer.shap_values(
                scaled_df
            )

            # 5. Extract SHAP values for class 1 (Placed)
            if isinstance(shap_values, list):

                values = np.asarray(
                    shap_values[1]
                )[0]

                base_value = np.asarray(
                    explainer.expected_value
                )[1]

            elif np.asarray(shap_values).ndim == 3:

                values = np.asarray(
                    shap_values
                )[0, :, 1]

                base_value = np.asarray(
                    explainer.expected_value
                )[1]

            else:

                values = np.asarray(
                    shap_values
                )[0]

                base_value = np.asarray(
                    explainer.expected_value
                ).item()

            # 6. Create SHAP Explanation object
            shap_explanation = shap.Explanation(
                values=values,
                base_values=float(base_value),
                data=scaled_df.iloc[0].values,
                feature_names=self.feature_names
            )

            # 7. Create feature importance DataFrame
            explanation = pd.DataFrame({
                "Feature": self.feature_names,
                "SHAP Value": values
            })

            explanation["Impact"] = np.where(
                explanation["SHAP Value"] > 0,
                "Supports Placed",
                "Supports Not Placed"
            )

            explanation["Absolute Impact"] = (
                explanation["SHAP Value"].abs()
            )

            explanation = explanation.sort_values(
                by="Absolute Impact",
                ascending=False
            ).reset_index(drop=True)

            # 8. Generate prediction
            prediction = int(
                model.predict(scaled_data)[0]
            )

            prediction_label = (
                "Placed" if prediction == 1
                else "Not Placed"
            )

            logging.info(
                "Model explanation completed successfully"
            )

            # 9. Return prediction and explanation
            return {
                "prediction": prediction_label,
                "base_value": float(base_value),
                "feature_importance": explanation,
                "shap_explanation": shap_explanation
            }

        except Exception as e:

            logging.exception(
                "Error occurred during model explanation"
            )

            raise CustomException(e, sys) from e
