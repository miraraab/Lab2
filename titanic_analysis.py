"""
Titanic Data Analysis and JSON Export
Author: [Your Name]
Description: Analyze Titanic passenger data, engineer features, and export to JSON
"""
 
import pandas as pd 
from datetime import datetime
import numpy as np
import json
from pathlib import Path
 
# Set up paths
DATA_DIR = Path("data")
CSV_FILE = DATA_DIR / "titanic.csv"
JSON_FILE = DATA_DIR / "titanic_data.json"
 
# Create data directory if it doesn't exist
DATA_DIR.mkdir(exist_ok=True)
 
print("Project setup complete!")
print(f"Data directory: {DATA_DIR}")
print(f"CSV file location: {CSV_FILE}")
# Load the dataset
df = pd.read_csv(CSV_FILE)

print(f"Dataset loaded successfully! Shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst few rows:")
print(df.head())
# Select numeric columns only
numeric_columns = df.select_dtypes(include='number')

# Calculate statistics
print("Mean:\n", numeric_columns.mean())
print("\nMedian:\n", numeric_columns.median())
print("\nStandard Deviation:\n", numeric_columns.std())
print("\n" + "="*50)
print("MISSING VALUES ANALYSIS")
print("="*50)

missing_data = {}
for col in df.columns:
    missing_count = df[col].isnull().sum()
    missing_percent = (missing_count / len(df)) * 100
    missing_data[col] = {"count": missing_count, "percent": round(missing_percent, 2)}
    print(f"{col}: {missing_count} missing ({missing_percent:.1f}%)")
    # Create a copy of the dataframe for feature engineering
df_features = df.copy()

# Feature 1: Family Size
df_features['FamilySize'] = df_features['SibSp'] + df_features['Parch'] + 1
print(df_features[['SibSp', 'Parch', 'FamilySize']].head(10))

# Feature 2: Is Alone
df_features['IsAlone'] = (df_features['FamilySize'] == 1)
print(df_features[['FamilySize', 'IsAlone']].head(10))

# Feature 3: Age Groups
def categorize_age(age):
    if pd.isna(age):
        return 'Unknown'
    elif age < 18:
        return 'Child'
    elif age < 30:
        return 'Young Adult'
    elif age < 50:
        return 'Adult'
    else:
        return 'Senior'

df_features['AgeGroup'] = df_features['Age'].apply(categorize_age)
print(df_features[['Age', 'AgeGroup']].head(10))

# Analyze feature differences between survivors and non-survivors
print("\n" + "="*50)
print("FEATURE ANALYSIS: SURVIVED vs NOT SURVIVED")
print("="*50)

print("\nFamily Size by Survival:")
family_survival = df_features.groupby('Survived')['FamilySize'].agg(['mean', 'median', 'std'])
print(family_survival)

print("\n" + "="*50)
print("FEATURE DIFFERENTIATION ANALYSIS")
print("="*50)

survived = df_features[df_features['Survived'] == 1]
not_survived = df_features[df_features['Survived'] == 0]

print("\nFamily Size:")
print(f"  Survived mean: {survived['FamilySize'].mean():.2f}")
print(f"  Not Survived mean: {not_survived['FamilySize'].mean():.2f}")
print(f"  Difference: {abs(survived['FamilySize'].mean() - not_survived['FamilySize'].mean()):.2f}")

#from datetime import datetime

class Passenger:
    def __init__(self, passenger_id, name, age, sex, survived, pclass,
                 fare, embarked=None, family_size=None, is_alone=None):
        self.passenger_id = int(passenger_id) if pd.notna(passenger_id) else None
        self.name = str(name) if pd.notna(name) else None
        self.age = float(age) if pd.notna(age) else None
        self.sex = str(sex) if pd.notna(sex) else None
        self.survived = int(survived) if pd.notna(survived) else None
        self.pclass = int(pclass) if pd.notna(pclass) else None
        self.fare = float(fare) if pd.notna(fare) else None
        self.embarked = str(embarked) if pd.notna(embarked) else None
        self.family_size = int(family_size) if pd.notna(family_size) else None
        self.is_alone = bool(is_alone) if pd.notna(is_alone) else None

    def to_dict(self):
        return {
            'passenger_id': self.passenger_id,
            'name': self.name,
            'age': self.age,
            'sex': self.sex,
            'survived': self.survived,
            'pclass': self.pclass,
            'fare': self.fare,
            'embarked': self.embarked,
            'family_size': self.family_size,
            'is_alone': self.is_alone
        }


class TitanicDataset:
    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.passengers = []
        self._create_passengers()

    def _create_passengers(self):
        for idx, row in self.dataframe.iterrows():
            passenger = Passenger(
                passenger_id=row.get('PassengerId', idx),
                name=row.get('Name', None),
                age=row.get('Age', None),
                sex=row.get('Sex', None),
                survived=row.get('Survived', None),
                pclass=row.get('Pclass', None),
                fare=row.get('Fare', None),
                embarked=row.get('Embarked', None),
                family_size=row.get('FamilySize', None),
                is_alone=row.get('IsAlone', None)
            )
            self.passengers.append(passenger)

    def get_summary_stats(self):
        survived_count = sum(1 for p in self.passengers if p.survived == 1)
        ages = [p.age for p in self.passengers if p.age is not None]
        fares = [p.fare for p in self.passengers if p.fare is not None]
        return {
            'total_passengers': len(self.passengers),
            'survived': survived_count,
            'did_not_survive': len(self.passengers) - survived_count,
            'average_age': round(sum(ages) / len(ages), 2),
            'average_fare': round(sum(fares) / len(fares), 2)
        }

    def to_json(self, filename='titanic_data.json'):
        data = {
            'metadata': {
                'dataset_name': 'Titanic Passenger Dataset',
                'export_date': datetime.now().isoformat(),
                'total_passengers': len(self.passengers),
                'survival_rate': round(self.dataframe['Survived'].mean(), 4)
            },
            'passengers': [p.to_dict() for p in self.passengers]
        }
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Data exported to {filename}")
        return data


# Run it
dataset = TitanicDataset(df_features)

stats = dataset.get_summary_stats()
print("\n" + "="*50)
print("SUMMARY STATISTICS")
print("="*50)
for key, value in stats.items():
    print(f"{key}: {value}")

dataset.to_json('data/titanic_data.json') #Bonus: IsAlone survival rate
print("\nSurvival rate — Alone vs Not Alone:")
print(df_features.groupby('IsAlone')['Survived'].mean().round(2))

# Bonus: AgeGroup survival rate
print("\nSurvival rate by Age Group:")
print(df_features.groupby('AgeGroup')['Survived'].mean().round(2))
# Load and inspect JSON
with open('data/titanic_data.json', 'r', encoding='utf-8') as f:
    json_data = json.load(f)

# Verify structure
print("="*50)
print("JSON VALIDATION")
print("="*50)

print(f"\nTop-level keys: {list(json_data.keys())}")
print(f"\nMetadata: {json_data['metadata']}")
print(f"\nTotal passengers in JSON: {len(json_data['passengers'])}")

# Check first passenger
print(f"\nFirst passenger: {json_data['passengers'][0]}")

# Verify expected keys in passenger
expected_keys = ['passenger_id', 'name', 'age', 'sex', 'survived', 'pclass', 'fare']
first = json_data['passengers'][0]
missing_keys = [k for k in expected_keys if k not in first]

if missing_keys:
    print(f"\nWARNING: Missing keys: {missing_keys}")
else:
    print(f"\nAll expected keys present ✓")
    print(f"Passenger count matches: {len(json_data['passengers']) == 891} ✓")

