
import os
import sys
import pickle

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.exception import CustomException


# Save Python object
def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)

        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys) from e


# Evaluate multiple classification models
def evaluate_models(X_train, y_train, X_test, y_test, models, params):
    try:
        report = {}

        for model_name, model in models.items():

            para = params[model_name]

            gs = GridSearchCV(
                model,
                para,
                cv=3,
                scoring="f1_macro",
                n_jobs=-1
            )

            gs.fit(X_train, y_train)

            best_model = gs.best_estimator_

            # Predictions
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)

            # Evaluation metrics
            train_model_score = f1_score(
                y_train, y_train_pred, average="macro"
            )

            test_model_score = f1_score(
                y_test, y_test_pred, average="macro"
            )

            report[model_name] = {
                "Train F1 Score": train_model_score,
                "Test F1 Score": test_model_score,
                "Accuracy": accuracy_score(y_test, y_test_pred),
                "Precision": precision_score(
                    y_test, y_test_pred, average="macro"
                ),
                "Recall": recall_score(
                    y_test, y_test_pred, average="macro"
                )
            }

        return report

    except Exception as e:
        raise CustomException(e, sys) from e


# Load Python object
def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys) from e
