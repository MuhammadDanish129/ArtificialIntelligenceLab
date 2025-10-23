import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Patch 1: Load data and check initial info
def load_data(file_path):
    print("\n=== Loading Data ===")
    df = pd.read_csv(file_path)
    print("Initial shape:", df.shape)
    print("\nMissing values before:\n", df.isnull().sum())
    return df

# Patch 2: Handle missing values
def handle_missing_values(df):
    print("\n=== Handling Missing Values ===")
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mean(), inplace=True)
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    print("Missing values after handling:\n", df.isnull().sum())
    return df

# Patch 3: Remove duplicates
def remove_duplicates(df):
    print("\n=== Removing Duplicate Rows ===")
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    print(f"Removed {before - after} duplicates. Shape now: {df.shape}")
    return df

# Patch 4: Remove outliers using IQR method
def remove_outliers_iqr(df, columns):
    print("\n=== Detecting and Handling Outliers (IQR Method) ===")
    def iqr_filter(df, col):
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        return df[(df[col] >= lower) & (df[col] <= upper)]
    
    for col in columns:
        before = df.shape[0]
        df = iqr_filter(df, col)
        after = df.shape[0]
        print(f"Outliers removed from {col}: {before - after}")
    print("Shape after removing outliers:", df.shape)
    return df

# Patch 5: Normalize numeric columns
def normalize_columns(df, columns):
    print("\n=== Normalizing Data (Min-Max Scaling) ===")
    scaler = MinMaxScaler()
    df[columns] = scaler.fit_transform(df[columns])
    print(f"Normalized columns: {columns}")
    return df

# Patch 6: Save cleaned data
def save_data(df, file_path):
    print("\n=== Saving Cleaned Data ===")
    df.to_csv(file_path, index=False)
    print(f"Saved cleaned data to {file_path}")

# ----------------------------
# Usage example:
# ----------------------------

df = load_data('D:/Muhammad Danish/University/ArtificialIntelligenceLab/Datasets/heart.csv')
df = handle_missing_values(df)
df = remove_duplicates(df)
df = remove_outliers_iqr(df, ['RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak'])
df = normalize_columns(df, ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak'])
save_data(df, 'D:/Muhammad Danish/University/ArtificialIntelligenceLab/Datasets/heart_cleaned.csv')

print("\n=== Sample Data After Preprocessing ===")
pd.set_option('display.max_columns', None)  # Show all columns when printing
print(df.head())