# Python Assignment: Data Analysis and Visualization with Iris Dataset

# ------------------------------
# Task 0: Import necessary libraries
# ------------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ------------------------------
# Task 1: Load and Explore the Dataset
# ------------------------------
try:
    # Load Iris dataset from sklearn
    iris_data = load_iris()
    
    # Create DataFrame
    df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)
    df['species'] = pd.Categorical.from_codes(iris_data.target, iris_data.target_names)
    
    # Display first 5 rows
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")
    
    # Dataset info and check for missing values
    print("Dataset info:")
    print(df.info(), "\n")
    
    print("Missing values per column:")
    print(df.isnull().sum(), "\n")
    
except Exception as e:
    print(f"Error loading the dataset: {e}")

# ------------------------------
# Task 2: Basic Data Analysis
# ------------------------------
try:
    # Basic statistics
    print("Statistical summary of numerical columns:")
    print(df.describe(), "\n")
    
    # Grouping by species and computing mean for numerical columns
    mean_by_species = df.groupby('species').mean()
    print("Mean values per species:")
    print(mean_by_species, "\n")
    
    # Observations
    print("Observations:")
    print("- Setosa has smaller petal length and width compared to Versicolor and Virginica.")
    print("- Sepal length and width vary slightly among species.\n")
    
except Exception as e:
    print(f"Error during analysis: {e}")

# ------------------------------
# Task 3: Data Visualization
# ------------------------------

# 1. Line chart: Petal length trends across samples
plt.figure(figsize=(8,5))
for species_name in df['species'].unique():
    subset = df[df['species'] == species_name]
    plt.plot(subset.index, subset['petal length (cm)'], label=species_name)
plt.title("Petal Length Trend by Species")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart: Average sepal width per species
plt.figure(figsize=(6,4))
mean_sepal_width = df.groupby('species')['sepal width (cm)'].mean()
mean_sepal_width.plot(kind='bar', color='skyblue')
plt.title("Average Sepal Width per Species")
plt.xlabel("Species")
plt.ylabel("Average Sepal Width (cm)")
plt.show()

# 3. Histogram: Distribution of petal width
plt.figure(figsize=(6,4))
plt.hist(df['petal width (cm)'], bins=10, color='orange', edgecolor='black')
plt.title("Distribution of Petal Width")
plt.xlabel("Petal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot: Sepal length vs Petal length
plt.figure(figsize=(6,4))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='Set1')
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.show()

# ------------------------------
# End of Assignment
# ------------------------------
print("Assignment completed: Data loaded, analyzed, and visualized successfully.")
