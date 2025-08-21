# titanic_eda.py - UPDATED FOOLPROOF VERSION
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import os

# ======================================================================
# 1. FILE LOADING WITH ERROR HANDLING
# ======================================================================
try:
    # Try common file locations
    possible_paths = [
        'titanic.csv',                     # Same folder
        'data/titanic.csv',                # In a data subfolder
        'train.csv',                       # Common Kaggle filename
        os.path.expanduser('~/Downloads/titanic.csv')  # Downloads folder
    ]
    
    df = None
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"Success! Loaded data from: {path}")
            break
    
    if df is None:
        print("\nERROR: Could not find Titanic dataset.")
        print("Possible solutions:")
        print("1. Place 'titanic.csv' in the same folder as this script")
        print("2. Or put it in a 'data' subfolder")
        print("3. Or update the 'possible_paths' list in the script")
        print("\nCurrent directory files:", os.listdir())
        exit()

except Exception as e:
    print(f"\nCRITICAL ERROR: {str(e)}")
    print("Please ensure:")
    print("- The file exists and isn't open in another program")
    print("- You have read permissions")
    exit()

# ======================================================================
# 2. DATA CLEANING (ONLY RUNS IF FILE LOADED SUCCESSFULLY)
# ======================================================================
# Fill missing ages with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing embarked with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop cabin column (too many missing values)
df.drop('Cabin', axis=1, inplace=True, errors='ignore')

# ======================================================================
# 3. FEATURE ENGINEERING
# ======================================================================
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

# Encode categorical variables
df['Sex'] = LabelEncoder().fit_transform(df['Sex'])       # Male=1, Female=0
df['Embarked'] = LabelEncoder().fit_transform(df['Embarked'])

# ======================================================================
# 4. VISUALIZATIONS (SAVED TO /outputs)
# ======================================================================
os.makedirs("outputs", exist_ok=True)

# Plot 1: Survival by Class
plt.figure(figsize=(8,5))
sns.barplot(x='Pclass', y='Survived', data=df, palette="viridis")
plt.title("Survival Rate by Passenger Class")
plt.savefig('outputs/survival_by_class.png')
plt.close()  # Prevents plot display in some environments

# Plot 2: Age Distribution
plt.figure(figsize=(10,6))
sns.histplot(data=df, x='Age', hue='Survived', bins=30, kde=True)
plt.title("Age Distribution by Survival Status")
plt.savefig('outputs/age_distribution.png')
plt.close()

print("\nSUCCESS! Created visualizations in /outputs folder:")
print(f"- {os.path.abspath('outputs/survival_by_class.png')}")
print(f"- {os.path.abspath('outputs/age_distribution.png')}")