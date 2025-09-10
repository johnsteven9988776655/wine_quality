
import pandas as pd # For data manipulation
import numpy as np # For numerical operations
import matplotlib.pyplot as plt # For plotting
import seaborn as sns # For enhanced visualizations
from sklearn.preprocessing import StandardScaler # For feature scaling
from sklearn.decomposition import PCA # For Principal Component Analysis
from sklearn.manifold import TSNE # For t-Distributed Stochastic Neighbor Embedding
import warnings # To manage warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
print("Libraries imported successfully.")

# Data Loading and Preparation
print("\n--- 1. LOADING AND PREPARING DATA ---")
try:
    red_wine = pd.read_csv('winequality-red.csv', sep=';')
    white_wine = pd.read_csv('winequality-white.csv', sep=';')
    print("Datasets 'winequality-red.csv' and 'winequality-white.csv' loaded successfully.")
except FileNotFoundError:
    print("Error: Make sure 'winequality-red.csv' and 'winequality-white.csv' are in the same directory.")
    exit()

# Add a 'wine_type' column to differentiate the wines and combine them
red_wine['wine_type'] = 'red'
white_wine['wine_type'] = 'white'
wines = pd.concat([red_wine, white_wine], ignore_index=True)

# Clean column names by replacing spaces with underscores
wines.columns = wines.columns.str.replace(' ', '_')
print("Datasets combined and column names cleaned.")
print(f"Combined dataset contains {wines.shape[0]} rows and {wines.shape[1]} columns.")

# Data Cleaning ---
print("\n--- 2. DATA CLEANING ---")

# Missing Value Check
print("\n--- 2.1 Checking for Missing Values ---")
missing_values = wines.isnull().sum()
if missing_values.sum() == 0:
    print("Answer: There are no missing values in the dataset. No handling is required.")
else:
    print("Answer: Missing values detected. Imputation or row removal would be necessary.")

# Outlier Identification using Histograms
print("\n--- 2.2 Identifying Outliers with Histograms ---")
features = wines.columns.drop(['quality', 'wine_type'])
plt.figure(figsize=(15, 12))
for i, feature in enumerate(features):
    plt.subplot(4, 3, i + 1)
    sns.histplot(wines[feature], bins=50, kde=True)
    plt.title(f'Histogram of {feature}')
    plt.xlabel('')
    plt.ylabel('')
plt.suptitle("Histograms of Wine Features to Identify Outliers", fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()
print()


# Feature Scaling
print("\n--- 2.3 Scaling Features ---")
print("Descriptive statistics before scaling show variables are on different scales:")
print(wines.describe())

# Separate features from the target variables
X = wines.drop(['quality', 'wine_type'], axis=1)
y = wines['quality']
wine_type = wines['wine_type']

# Apply StandardScaler to standardize features to mean=0 and variance=1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

print("\nAnswer: StandardScaler was applied because algorithms like PCA are sensitive to feature scales.")
print("Head of data after standardization:")
print(X_scaled_df.head())

# Feature Analysis
print("\n--- 3. FEATURE ANALYSIS ---")

# Low Variance Feature Check
print("\n--- 3.1 Checking for Low Variance Features ---")
# This check is performed on the ORIGINAL data before scaling
variances_before_scaling = X.var()
plt.figure(figsize=(10, 6))
variances_before_scaling.sort_values().plot(kind='barh')
plt.title('Variance of Original Features (Before Scaling)')
plt.xlabel('Variance')
plt.show()
print("Answer: No features have a variance close to zero that would warrant removal.")

# Correlated Feature Check
print("\n--- 3.2 Checking for Correlated Features ---")
correlation_matrix = X_scaled_df.corr().abs()
correlation_pairs = correlation_matrix.unstack()
sorted_pairs = correlation_pairs.sort_values(kind="quicksort", ascending=False)
highest_correlations = sorted_pairs[sorted_pairs < 1.0]

print("Top 5 most correlated feature pairs:")
print(highest_correlations.head(5))

# Drop the column with the highest correlation to reduce redundancy
X_reduced_corr = X_scaled_df.drop('total_sulfur_dioxide', axis=1)
print("\nAnswer: 'total_sulfur_dioxide' and 'free_sulfur_dioxide' are highly correlated (0.72). To reduce redundancy, 'total_sulfur_dioxide' was removed.")
print(f"Data shape after dropping column: {X_reduced_corr.shape}")


# Dimensionality Reduction 
print("\n--- 4. DIMENSIONALITY REDUCTION ---")

# Apply at least two different methods
print("\n--- 4.1 Applying PCA and t-SNE ---")

# Method 1: Principal Component Analysis (PCA)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_reduced_corr)
print("PCA complete.")

# Method 2: t-Distributed Stochastic Neighbor Embedding (t-SNE)
print("Running t-SNE... (this may take a moment)")
tsne = TSNE(n_components=2, random_state=42, perplexity=50, n_iter=1000)
X_tsne = tsne.fit_transform(X_reduced_corr)
print("t-SNE complete.")
# Compare the results
print()

# Visualization 
print("\n--- 5. VISUALIZATION OF REDUCED DATASET ---")

# Create a new DataFrame for plotting the reduced data
df_plot = pd.DataFrame({
    'pca1': X_pca[:, 0],
    'pca2': X_pca[:, 1],
    'tsne1': X_tsne[:, 0],
    'tsne2': X_tsne[:, 1],
    'quality': y,
    'wine_type': wine_type
})

# Create 2D plots of the reduced dataset
plt.figure(figsize=(18, 8))
# PCA Plot
plt.subplot(1, 2, 1)
sns.scatterplot(data=df_plot, x='pca1', y='pca2', hue='wine_type', alpha=0.7)
plt.title('PCA of Wine Dataset by Type', fontsize=16)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
# t-SNE Plot
plt.subplot(1, 2, 2)
sns.scatterplot(data=df_plot, x='tsne1', y='tsne2', hue='wine_type', alpha=0.7)
plt.title('t-SNE of Wine Dataset by Type', fontsize=16)
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.suptitle('Comparison of PCA and t-SNE for Wine Type Separation', fontsize=20)
plt.show()

print()


# Reflection 
print("\n--- 6. REFLECTION ---")
print()
print("\n--- 6.2 What trade-offs did you face between accuracy and dimensionality? ---")
# Use a line graph to show the cumulative variance explained by all possible PCA components
pca_full = PCA(random_state=42).fit(X_reduced_corr)
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
plt.title('Cumulative Variance Explained by PCA Components')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.axhline(y=0.95, color='r', linestyle='--', label='95% Explained Variance Threshold')
plt.grid(True)
plt.legend()
plt.show()



