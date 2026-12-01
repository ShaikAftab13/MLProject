import os
import sys
import numpy as np
import pandas as pd
import dill
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score
from src.exception import CustomException

def save_object(file_path, obj):
    try:
        dir_path=os.path.dirname(file_path)

        os.makedirs(dir_path,exist_ok=True)

        with open(file_path,"wb") as file_obj:
            dill.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e,sys)

def evaluate_model(X_train, y_train, X_test, y_test, models, params):
    try:
        report = {}
        trained_models = {}

        for model_name, model in models.items():

            print(f"\nTraining {model_name}...")

            param_grid = params[model_name]

            gs = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=3,
                scoring="r2",
                n_jobs=-1,
                verbose=1
            )

            gs.fit(X_train, y_train)

            # Get the best tuned model
            best_model = gs.best_estimator_

            # Save the tuned model in dictionary
            trained_models[model_name] = best_model

            # Predictions
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)

            # Evaluation
            train_score = r2_score(y_train, y_train_pred)
            test_score = r2_score(y_test, y_test_pred)

            report[model_name] = {
                "Train R2": train_score,
                "Test R2": test_score,
                "Best Parameters": gs.best_params_,
                "Best CV Score": gs.best_score_
            }

        return report, trained_models

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    try:
        with open(file_path,'rb') as file_obj:
            return dill.load(file_obj)

    except Exception as e:
        raise CustomException(e,sys)