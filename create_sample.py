import pandas as pd

df = pd.read_csv(
    "amazon_reviews_us_Mobile_Apps_v1_00.tsv",
    sep="\t",
    nrows=50000
)

df.to_csv(
    "amazon_reviews_sample.csv",
    index=False
)

print("Sample Dataset Created Successfully")