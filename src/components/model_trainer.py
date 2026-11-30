
import os
import sys
from dataclasses import dataclass

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor
)

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from sklearn.metrics import r2_score

from src.logger import logging
from src.exception import CustomException
from src.utils import save_object, evaluate_model


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join(
        "artifacts", "model.pkl"
    )


class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_arr, test_arr):

        try:
            logging.info("Splitting training and test input data")

            # Separate features and target
            X_train = train_arr[:, :-1]
            y_train = train_arr[:, -1]

            X_test = test_arr[:, :-1]
            y_test = test_arr[:, -1]

            # Define models
            models = {
                "Random Forest": RandomForestRegressor(),
                "Decision Tree": DecisionTreeRegressor(),
                "Gradient Boosting": GradientBoostingRegressor(),
                "Linear Regression": LinearRegression(),
                "K-Neighbors Regressor": KNeighborsRegressor(),
                "XGBoost Regressor": XGBRegressor(),
                "CatBoost Regressor": CatBoostRegressor(
                    verbose=False,
                    allow_writing_files=False
                ),
                "AdaBoost Regressor": AdaBoostRegressor()
            }

            # Define hyperparameters
            params = {

                "Random Forest": {
                    "n_estimators": [100, 200],
                    "max_depth": [None, 5, 10],
                    "min_samples_split": [2, 5],
                    "min_samples_leaf": [1, 2],
                    "max_features": ["sqrt", 1.0]
                },

                "Decision Tree": {
                    "criterion": [
                        "squared_error",
                        "friedman_mse"
                    ],
                    "max_depth": [None, 5, 10],
                    "min_samples_split": [2, 5],
                    "min_samples_leaf": [1, 2]
                },

                "Gradient Boosting": {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "max_depth": [2, 3],
                    "min_samples_split": [2, 5],
                    "min_samples_leaf": [1, 2],
                    "subsample": [0.8, 1.0]
                },

                "Linear Regression": {
                    "fit_intercept": [True, False]
                },

                "K-Neighbors Regressor": {
                    "n_neighbors": [3, 5, 7],
                    "weights": ["uniform", "distance"],
                    "p": [1, 2]
                },

                "XGBoost Regressor": {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "max_depth": [3, 5],
                    "subsample": [0.8, 1.0],
                    "colsample_bytree": [0.8, 1.0]
                },

                "CatBoost Regressor": {
                    "iterations": [100, 200],
                    "depth": [4, 6],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "l2_leaf_reg": [1, 3]
                },

                "AdaBoost Regressor": {
                    "n_estimators": [50, 100],
                    "learning_rate": [0.01, 0.1, 1.0],
                    "loss": ["linear", "square"]
                }
            }

            logging.info("Starting model evaluation")

            # Evaluate all models using GridSearchCV
            model_report, trained_models = evaluate_model(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                params=params
            )

            # Print model evaluation report
            for model_name, scores in model_report.items():
                logging.info(
                    f"{model_name}: {scores}"
                )

            # Select best model using CV score
            best_model_name = max(
                model_report,
                key=lambda name: model_report[name]["Best CV Score"]
            )

            best_model_score = model_report[best_model_name]["Best CV Score"]

            # Get the actual tuned model
            best_model = trained_models[best_model_name]

            logging.info(f"Best Model Name: {best_model_name}")
            logging.info(f"Best CV Score: {best_model_score}")

            # Check minimum acceptable score
            if best_model_score < 0.6:
                raise ValueError(
                    "No suitable model found. Best CV R2 score is below 0.6"
                )

            logging.info("Best model selected successfully")

            # Save the tuned model
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            # Final evaluation on test data
            predicted = best_model.predict(X_test)
            test_r2 = r2_score(y_test, predicted)

            logging.info(f"Final Test R2 Score: {test_r2}")

            return test_r2

        except Exception as e:
            raise CustomException(e, sys)
