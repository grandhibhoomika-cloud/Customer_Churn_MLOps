import os
import sys

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from src.components.data_transformation import DataTransformation
from src.exception import CustomException
from src.logger import logger
from src.utils import save_object


class ModelTrainerConfig:

    def __init__(self):

        self.model_file_path = os.path.join(
            "artifacts",
            "model.pkl"
        )


class ModelTrainer:

    def __init__(self):

        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self):

        try:

            logger.info("Starting Data Transformation")

            transformation = DataTransformation()

            X_train, X_test, y_train, y_test = (
                transformation.initiate_data_transformation()
            )

            logger.info("Data Transformation Completed")

            model = LogisticRegression(
                random_state=42,
                max_iter=1000
            )

            logger.info("Model Training Started")

            model.fit(
                X_train,
                y_train
            )

            logger.info("Model Training Completed")

            y_pred = model.predict(
                X_test
            )

            accuracy = accuracy_score(
                y_test,
                y_pred
            )

            print("\nAccuracy :", accuracy)

            print("\nConfusion Matrix")

            print(
                confusion_matrix(
                    y_test,
                    y_pred
                )
            )

            print("\nClassification Report")

            print(
                classification_report(
                    y_test,
                    y_pred
                )
            )

            logger.info("Saving Model")

            save_object(

                self.model_trainer_config.model_file_path,

                model

            )

            logger.info("Model Saved Successfully")

            return accuracy

        except Exception as e:

            logger.error(e)

            raise CustomException(e, sys)


if __name__ == "__main__":

    trainer = ModelTrainer()

    trainer.initiate_model_trainer()