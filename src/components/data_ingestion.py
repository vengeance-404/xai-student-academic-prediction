
import os
import sys
import pandas as pd

from dataclasses import dataclass
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:

    train_data_path: str = os.path.join(
        "artifacts", "train.csv"
    )

    test_data_path: str = os.path.join(
        "artifacts", "test.csv"
    )

    raw_data_path: str = os.path.join(
        "artifacts", "data.csv"
    )


class DataIngestion:

    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):

        logging.info("Entered the data ingestion method")

        try:

            # Read the dataset
            df = pd.read_csv(os.path.join('NoteBook', 'data', 'student_dataset_10000_rows_encoded.csv'))

            logging.info("Dataset loaded successfully")

            # Check whether target column exists
            target_column = "placement_status"

            if target_column not in df.columns:
                raise ValueError(
                    f"Target column '{target_column}' not found"
                )

            # Check missing values
            if df.isnull().sum().any():
                raise ValueError(
                    "Dataset contains missing values"
                )

            # Check target values
            if not set(df[target_column].unique()).issubset({0, 1}):
                raise ValueError(
                    "Target column must contain only 0 and 1"
                )

            logging.info("Dataset validation completed")

            # Create artifacts directory
            os.makedirs(
                os.path.dirname(
                    self.ingestion_config.train_data_path
                ),
                exist_ok=True
            )

            # Save raw dataset
            df.to_csv(
                self.ingestion_config.raw_data_path,
                index=False
            )

            logging.info("Raw dataset saved successfully")

            # Stratified train-test split
            logging.info("Starting train-test split")

            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42,
                stratify=df[target_column]
            )

            # Save training dataset
            train_set.to_csv(
                self.ingestion_config.train_data_path,
                index=False
            )

            # Save testing dataset
            test_set.to_csv(
                self.ingestion_config.test_data_path,
                index=False
            )

            logging.info("Train-test split completed successfully")

            logging.info(
                f"Training dataset shape: {train_set.shape}"
            )

            logging.info(
                f"Testing dataset shape: {test_set.shape}"
            )

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            logging.exception("Error occurred during data ingestion")
            raise CustomException(e, sys) from e


if __name__ == "__main__":

    obj = DataIngestion()

    train_data, test_data = obj.initiate_data_ingestion()

    print("Training data path:", train_data)
    print("Testing data path:", test_data)
