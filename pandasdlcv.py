import pandas as pd

data = {
    'name': ['a', 'b', 'c'],
    'age': [20,21,22],
    'marks': [85,90,88]
}
df= pd.DataFrame(data)
print("DataFrame:")
print(df)
print(df.head(2))
print(df.tail(2))
print(df.columns)
print(df.shape)
print(df.info)
print(df.describe)
filter=df[df['age']>28]
print(filter)
name=df.loc[0,'age']
print(name)
df.dropna
df.fillna(0)
