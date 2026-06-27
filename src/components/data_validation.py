import pandas as pd

class DataValidation:


    def __init__(self):

        self.raw_data_path = "artifacts/raw.csv"

    def initiate_data_validation(self):

        df = pd.read_csv(self.raw_data_path)

        print("Dataset Shape:")
        print(df.shape)

        print("\nMissing Values:")
        print(df.isnull().sum()) 

        print("\nDuplicate values")
        print(df.duplicated().sum())

        print("\nData Types:")
        print(df.dtypes)

        print("\nUnique Values in TotalCharges:")
        print(df["TotalCharges"].head(20))
        print((df["TotalCharges"] == " ").sum())

        df["TotalCharges"] = df["TotalCharges"].replace(" ", pd.NA)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])
        df["TotalCharges"] = df["TotalCharges"].fillna(
        df["TotalCharges"].median()
)
        print(df["TotalCharges"].dtype)

        print(df["TotalCharges"].isnull().sum())


obj = DataValidation()

obj.initiate_data_validation()
df = pd.read_csv("artifacts/raw.csv")
for col in df.columns:

    print(col)

    print(df[col].unique())

    print("-"*50)
for col in df.columns:

    print(col, ":", len(df[col].unique()))

