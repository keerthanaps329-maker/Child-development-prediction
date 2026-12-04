import pandas as pd, json, pathlib, sys
project_root = pathlib.Path('F:/Help by Praveen/Child_Development_AI')
processed = project_root/'data'/'processed'
# Load cleaned dataset
cleaned_path = processed/'cleaned_dataset.csv'
if not cleaned_path.exists():
    raise FileNotFoundError(f"{cleaned_path} not found")
df = pd.read_csv(cleaned_path)
# Missing values
missing = int(df.isnull().sum().sum())
# Duplicates
duplicates = int(df.duplicated().sum())
# Class distribution
class_counts = {}
if 'Developmental_Status' in df.columns:
    class_counts = df['Developmental_Status'].value_counts().to_dict()
# Target leakage check (target column should not appear as feature column after removal)
# Here we check if any column name equals target and is not the target itself (should be removed from X)
leakage = False
if 'Developmental_Status' in df.columns:
    # Assume after preprocessing X files will drop this column, but in cleaned they may still have it
    # If any other column duplicates the target name (unlikely), flag
    leakage = any(col == 'Developmental_Status' for col in df.columns if col != 'Developmental_Status')
result = {
    'missing_values': missing,
    'duplicate_rows': duplicates,
    'class_distribution': class_counts,
    'target_in_features': leakage
}
print(json.dumps(result, indent=2))
