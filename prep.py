from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# read the first CSV file in the data folder
csv_path = next(Path("data").glob("*.csv"))
print(f"reading {csv_path}")
df = pd.read_csv(csv_path)

# clean the column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# convert the "revenue" and "weekend" columns to binary values
for col in ["revenue", "weekend"]:
    df[col] = df[col].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)

# delete duplicates rows
before = len(df)
df = df.drop_duplicates()
print("deleted rows: ", before - len(df))

# cut the dataset into train and test sets 80 / 20
df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)

# save the train and test sets to CSV files
df_train.to_csv("data/train.csv", index=False)
df_test.to_csv("data/test.csv", index=False)

print("data: ", df.shape)
print("train: ", df_train.shape, "| test: ", df_test.shape)
print("purchase rate: ", round(df_train["revenue"].mean(), 3))
print()
print(df.dtypes)
