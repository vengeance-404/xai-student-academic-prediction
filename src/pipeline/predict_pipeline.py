
import os
import sys
import pandas as pd

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object


class CustomData:

    def __init__(
        self,
        study_hours: float,
        attendance: float,
        sleep_hours: float,
        internet_usage: float,
        assignments_completed: int,
        previous_score: float
    ):

        self.study_hours = study_hours
        self.attendance = attendance
        self.sleep_hours = sleep_hours
        self.internet_usage = internet_usage
        self.assignments_completed = assignments_completed
        self.previous_score = previous_score

    def get_data_as_dataframe(self):

        try:
            custom_data_input_dict = {
                "study_hours": [self.study_hours],
                "attendance": [self.attendance],
                "sleep_hours": [self.sleep_hours],
                "internet_usage": [self.internet_usage],
                "assignments_completed": [self.assignments_completed],
                "previous_score": [self.previous_score]
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise CustomException(e, sys) from e


class PredictPipeline:

    def __init__(self):
        pass

    def predict(self, features):

        try:
            logging.info("Starting prediction pipeline")

            model_path = os.path.join(
                "artifacts",
                "model.pkl"
            )

            preprocessor_path = os.path.join(
                "artifacts",
                "preprocessor.pkl"
            )

            logging.info("Loading trained model and preprocessor")

            model = load_object(model_path)
            preprocessor = load_object(preprocessor_path)

            expected_columns = [
                "study_hours",
                "attendance",
                "sleep_hours",
                "internet_usage",
                "assignments_completed",
                "previous_score"
            ]

            # Ensure input features are in the correct order
            features = features[expected_columns]

            logging.info("Transforming input features")

            data_scaled = preprocessor.transform(features)

            logging.info("Making prediction")

            predictions = model.predict(data_scaled)

            # Convert numeric predictions into labels
            prediction_labels = [
                "Placed" if int(prediction) == 1 else "Not Placed"
                for prediction in predictions
            ]

            logging.info("Prediction completed successfully")

            return prediction_labels

        except Exception as e:
            logging.exception("Error occurred during prediction")
            raise CustomException(e, sys) from e


if __name__ == "__main__":

    try:
        # Sample student details
        custom_data = CustomData(
            study_hours=6,
            attendance=85,
            sleep_hours=7,
            internet_usage=4,
            assignments_completed=9,
            previous_score=75
        )

        # Convert input into DataFrame
        student_data = custom_data.get_data_as_dataframe()

        print("\nStudent Details:")
        print(student_data)

        # Make prediction
        predict_pipeline = PredictPipeline()

        prediction = predict_pipeline.predict(student_data)

        print("\nPlacement Prediction:", prediction[0])

    except Exception as e:
        print(f"Prediction Failed: {e}")
