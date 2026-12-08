
import os
import sys
import pandas as pd
import numpy as np

from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join(
        "artifacts",
        "preprocessor.pkl"
    )


class DataTransformation:

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):

        try:
            logging.info("Creating StandardScaler object")

            scaler = StandardScaler()

            return scaler

        except Exception as e:
            raise CustomException(e, sys) from e

    def initiate_data_transformation(self, train_path, test_path):

        try:
            logging.info("Starting data transformation")

            # Read training and testing datasets
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Train and test datasets loaded")

            target_column = "placement_status"

            # Separate input features and target variable
            X_train = train_df.drop(
                        columns=[target_column, "exam_score"]
            )
            y_train = train_df[target_column]

            X_test = test_df.drop(
                columns=[target_column, "exam_score"]
            )
            y_test = test_df[target_column]

            logging.info("Separated input features and target")

            # Check feature consistency
            if list(X_train.columns) != list(X_test.columns):
                raise ValueError(
                    "Training and testing feature columns do not match"
                )

            # Create scaler object
            preprocessing_obj = self.get_data_transformer_object()

            # Fit scaler only on training data
            X_train_arr = preprocessing_obj.fit_transform(X_train)

            # Transform testing data using the same scaler
            X_test_arr = preprocessing_obj.transform(X_test)

            logging.info("Feature scaling completed")

            # Combine scaled features with target variable
            train_arr = np.c_[
                X_train_arr,
                np.array(y_train)
            ]

            test_arr = np.c_[
                X_test_arr,
                np.array(y_test)
            ]

            logging.info("Saving preprocessing object")

            # Save scaler
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            logging.info("Data transformation completed successfully")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            logging.exception("Error occurred during data transformation")
            raise CustomException(e, sys) from e
