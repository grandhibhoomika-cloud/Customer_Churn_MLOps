import os
import sys

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from src.exception import CustomException
from src.logger import logger
from src.utils import save_object


class DataTransformationConfig:

    def __init__(self):

        self.preprocessor_obj_file_path = os.path.join(
            "artifacts",
            "preprocessor.pkl"
        )

        self.raw_data_path = os.path.join(
            "artifacts",
            "raw.csv"
        )


class DataTransformation:

    def __init__(self):

        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):

        try:

            numerical_columns = [
                "SeniorCitizen",
                "tenure",
                "MonthlyCharges",
                "TotalCharges"
            ]

            categorical_columns = [
                "gender",
                "Partner",
                "Dependents",
                "PhoneService",
                "MultipleLines",
                "InternetService",
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
                "Contract",
                "PaperlessBilling",
                "PaymentMethod"
            ]

            num_pipeline = Pipeline(

                steps=[

                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),

                    (
                        "scaler",
                        StandardScaler()
                    )

                ]
            )

            cat_pipeline = Pipeline(

                steps=[

                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),

                    (
                        "onehotencoder",
                        OneHotEncoder(handle_unknown="ignore")
                    )

                ]
            )

            preprocessor = ColumnTransformer(

                transformers=[

                    (
                        "num_pipeline",
                        num_pipeline,
                        numerical_columns
                    ),

                    (
                        "cat_pipeline",
                        cat_pipeline,
                        categorical_columns
                    )

                ]

            )

            logger.info("Preprocessor Created Successfully")

            return preprocessor

        except Exception as e:

            raise CustomException(e, sys)

    def initiate_data_transformation(self):

        try:

            logger.info("Reading Dataset")

            df = pd.read_csv(
                self.data_transformation_config.raw_data_path
            )

            # Fix TotalCharges
            df["TotalCharges"] = df["TotalCharges"].replace(
                " ",
                pd.NA
            )

            df["TotalCharges"] = pd.to_numeric(
                df["TotalCharges"],
                errors="coerce"
            )

            logger.info("TotalCharges Converted Successfully")

            X = df.drop(
                columns=["Churn"]
            )

            y = df["Churn"]

            X_train, X_test, y_train, y_test = train_test_split(

                X,
                y,

                test_size=0.2,

                random_state=42

            )

            logger.info("Train Test Split Completed")

            preprocessor = self.get_data_transformer_object()

            X_train = preprocessor.fit_transform(
                X_train
            )

            X_test = preprocessor.transform(
                X_test
            )

            logger.info("Data Transformation Completed")

            save_object(

                self.data_transformation_config.preprocessor_obj_file_path,

                preprocessor

            )

            logger.info("Preprocessor Saved Successfully")

            return (

                X_train,

                X_test,

                y_train,

                y_test

            )

        except Exception as e:

            raise CustomException(e, sys)


if __name__ == "__main__":

    obj = DataTransformation()

    X_train, X_test, y_train, y_test = obj.initiate_data_transformation()

    print(X_train.shape)

    print(X_test.shape)