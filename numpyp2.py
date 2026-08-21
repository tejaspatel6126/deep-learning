
import pandas as pd
import numpy as np

# Read CSV file
data = pd.read_csv(r"C:\Users\91953\OneDrive\Desktop\lovepython\house_data.csv",nrows=10)

# Select one feature
area = data["Area_SqFt"]

print("Area:", area)

# NumPy Operations
print("Sum =", np.sum(area))
print("Mean =", np.mean(area))
print("Maximum =", np.max(area))
print("Minimum =", np.min(area))
print("Median =", np.median(area))
print("Standard Deviation =", np.std(area))
print("Variance =", np.var(area))
print("Square Root =", np.sqrt(area))
print("Square =", np.square(area))
print("Sorted =", np.sort(area))
print("Unique Values =", np.unique(area))
print("Size =", np.size(area))
print("Shape =", np.shape(area))