
import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

from src.exception import CustomException
from src.logger import logging


class TrainPipeline:

    def __init__(self):
        pass

    def start_training(self):
        try:
            logging.info("Starting the complete training pipeline")

            # Step 1: Data Ingestion
            logging.info("Step 1: Starting Data Ingestion")

            data_ingestion = DataIngestion()

            train_data_path, test_data_path = (
                data_ingestion.initiate_data_ingestion()
            )

            logging.info("Data Ingestion completed successfully")

            # Step 2: Data Transformation
            logging.info("Step 2: Starting Data Transformation")

            data_transformation = DataTransformation()

            train_arr, test_arr, preprocessor_path = (
                data_transformation.initiate_data_transformation(
                    train_data_path,
                    test_data_path
                )
            )

            logging.info("Data Transformation completed successfully")

            # Step 3: Model Training
            logging.info("Step 3: Starting Model Training")

            model_trainer = ModelTrainer()

            model_report = model_trainer.initiate_model_trainer(
                train_arr,
                test_arr
            )

            logging.info("Model Training completed successfully")

            logging.info("Complete Training Pipeline executed successfully")

            return model_report

        except Exception as e:
            logging.exception("Error occurred in Training Pipeline")
            raise CustomException(e, sys) from e


if __name__ == "__main__":

    try:
        pipeline = TrainPipeline()

        report = pipeline.start_training()

        print("\nTraining Pipeline Completed Successfully!")

        print("\nFinal Model Report:")
        print(report)

    except Exception as e:
        print(f"\nTraining Pipeline Failed: {e}")
