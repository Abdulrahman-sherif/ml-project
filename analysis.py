import pandas as pd

train = pd.read_csv("data/train.csv")

print("Number of rows: ", len(train))
print("Purchase rate: ", round(train["revenue"].mean(), 3))
print()

# num cols: correlation with revenue
num = train.select_dtypes(include="number").drop(columns=["revenue"])
corr = num.corrwith(train["revenue"]).sort_values()

print(" strongest 5 negative correlations (the more it increases, the less likely a purchase is): ")
print(corr.head(5).round(3).to_string())
print()
print(" strongest 5 positive correlations (the more it increases, the more likely a purchase is): ")
print(corr.tail(5).round(3).to_string())
print()

# categorical columns: purchase rate by category
for col in ["month", "visitortype"]:
    table = (
        train.groupby(col)["revenue"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
        .round(3)
    )
    print(f"Purchase rate by {col}:")
    print(table.to_string())
    print()
