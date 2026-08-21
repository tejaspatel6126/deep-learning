# Import NumPy
import numpy as np

# -----------------------------
# Array Creation
# -----------------------------

arr1 = np.array([10, 20, 30, 40, 50])
print("1D Array:")
print(arr1)

arr2 = np.array([[1, 2, 3],
                 [4, 5, 6],
                 [7, 8, 9]])

print("\n2D Array:")
print(arr2)

# -----------------------------
# Indexing
# -----------------------------

print("\nFirst Element:", arr1[0])
print("Last Element:", arr1[-1])

print("Element at Row 2 Column 3:", arr2[1][2])

# -----------------------------
# Slicing
# -----------------------------

print("\nArray Slice:", arr1[1:4])

print("\nFirst Two Rows:")
print(arr2[:2])

print("\nSecond Column:")
print(arr2[:,1])

# -----------------------------
# Arithmetic Operations
# -----------------------------

a = np.array([2,4,6])

b = np.array([1,3,5])

print("\nAddition:")
print(a + b)

print("\nSubtraction:")
print(a - b)

print("\nMultiplication:")
print(a * b)

print("\nDivision:")
print(a / b)

# -----------------------------
# Basic Numerical Operations
# -----------------------------

print("\nSum:", np.sum(a))
print("Mean:", np.mean(a))
print("Maximum:", np.max(a))
print("Minimum:", np.min(a))