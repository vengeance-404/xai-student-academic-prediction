
import os
import sys
import numpy as np

from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class ModelTrainerConfig:

    trained_model_file_path = os.path.join(
        "artifacts",
        "model.pkl"
    )


class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):

        try:

            logging.info("Starting model training")

            # Separate input features and target variable
            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            logging.info("Separated features and target")

            # Define classification models
            models = {
                "Logistic Regression": LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced"
                ),

                "Decision Tree": DecisionTreeClassifier(
                    random_state=42,
                    class_weight="balanced"
                ),

                "Random Forest": RandomForestClassifier(
                    random_state=42,
                    class_weight="balanced"
                ),

                "XGBoost": XGBClassifier(
                    random_state=42,
                    eval_metric="logloss"
                )
            }

            # Define hyperparameter grids
            params = {

                "Logistic Regression": {
                    "C": [0.1, 1, 10]
                },

                "Decision Tree": {
                    "max_depth": [3, 5, 10, None],
                    "min_samples_split": [2, 5, 10]
                },

                "Random Forest": {
                    "n_estimators": [100, 200],
                    "max_depth": [5, 10, None],
                    "min_samples_split": [2, 5]
                },

                "XGBoost": {
                    "n_estimators": [100, 200],
                    "max_depth": [3, 5],
                    "learning_rate": [0.01, 0.1]
                }
            }

            report = {}
            best_model = None
            best_model_name = None
            best_score = -1

            # Train and evaluate each model
            for model_name, model in models.items():

                logging.info(
                    f"Training and tuning {model_name}"
                )

                grid_search = GridSearchCV(
                    estimator=model,
                    param_grid=params[model_name],
                    cv=3,
                    scoring="f1_macro",
                    n_jobs=-1,
                    verbose=1
                )

                grid_search.fit(X_train, y_train)

                # Get best estimator
                tuned_model = grid_search.best_estimator_

                # Predict on test data
                y_test_pred = tuned_model.predict(X_test)

                # Calculate evaluation metrics
                accuracy = accuracy_score(
                    y_test, y_test_pred
                )

                precision = precision_score(
                    y_test,
                    y_test_pred,
                    average="macro",
                    zero_division=0
                )

                recall = recall_score(
                    y_test,
                    y_test_pred,
                    average="macro",
                    zero_division=0
                )

                f1 = f1_score(
                    y_test,
                    y_test_pred,
                    average="macro",
                    zero_division=0
                )

                # Store model performance
                report[model_name] = {
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall,
                    "F1 Score": f1,
                    "Best Parameters": grid_search.best_params_
                }

                logging.info(
                    f"{model_name} test F1 Score: {f1}"
                )

                # Select best model using test F1
                # NOTE: See explanation below for proper model selection.
                if grid_search.best_score_ > best_score:

                    best_score = grid_search.best_score_
                    best_model = tuned_model
                    best_model_name = model_name

            # Save best model
            if best_model is None:
                raise Exception("No model was trained successfully")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            logging.info(
                f"Best model selected: {best_model_name}"
            )

            logging.info(
                f"Best cross-validation Macro F1: {best_score}"
            )

            logging.info("Model training completed")

            print("\nModel Evaluation Report:")
            for name, metrics in report.items():
                print(f"\n{name}:")
                for metric, value in metrics.items():
                    print(f"{metric}: {value}")

            print("\nBest Model:", best_model_name)

            print("\nClassification Report:")
            print(
                classification_report(
                    y_test,
                    best_model.predict(X_test),
                    zero_division=0
                )
            )

            print("\nConfusion Matrix:")
            print(
                confusion_matrix(
                    y_test,
                    best_model.predict(X_test)
                )
            )

            return report

        except Exception as e:
            logging.exception("Error occurred during model training")
            raise CustomException(e, sys) from e
