import os
import pandas as pd


class DataIngestion:

    def __init__(self):

        self.raw_data_path = "artifacts/raw.csv"

        os.makedirs("artifacts", exist_ok=True)

    def initiate_data_ingestion(self):

        df = pd.read_csv("customer_churn.csv")
    

        print(df.head())

        df.to_csv(self.raw_data_path, index=False)

        print("Raw data saved successfully")




obj = DataIngestion()

obj.initiate_data_ingestion()

