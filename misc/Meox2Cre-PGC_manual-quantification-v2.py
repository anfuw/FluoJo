import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import os
# 1. Define the directory where your analysis results are saved
current_dir = Path(os.getcwd())
results_dir = current_dir / "interactive_quantification_results"

print(f"Reading results from {results_dir}")
# 2. Iterate through all the exported analysis CSVs
summary_data = []
for csv_path in results_dir.glob("*_analysis_results.csv"):
    # Extract a clean sample name from the file name
    sample_name = csv_path.name.replace("_analysis_results.csv", "")
    df = pd.read_csv(csv_path)

    has_stella = "Stella+" in df.columns

    if has_stella:
        # Identify the composite PGC gates directly from the base gate columns
        df["2pos_PGC"] = (
            (df["Epi"] == 1) & (df["Stella+"] == 1) & (df["2pos"] == 1)
        ).astype(int)
        df["GFP+_PGC_all"] = (
            (df["Epi"] == 1) & (df["Stella+"] == 1) & (df["GFP+"] == 1)
        ).astype(int)
        df["GFP+_only_PGC"] = (
            (df["Epi"] == 1) & (df["GFP+_PGC_all"] == 1) & (df["2pos_PGC"] == 0)
        ).astype(int)
        df["GFP-_PGC"] = (
            (df["Epi"] == 1) & (df["Stella+"] == 1) & (df["GFP+"] == 0)
        ).astype(int)
    
    # Initialize the dictionary WITHOUT Total_Cells
    sample_counts = {
        'Sample': sample_name, 
        'Epi': 0,
        'GFP+': 0,
        '2pos': 0,
        'Total_PGCs': 0 if has_stella else np.nan,
        '2pos_PGCs': 0 if has_stella else np.nan,
        'GFP+_PGCs_all': 0 if has_stella else np.nan,
        'GFP+_only_PGCs': 0 if has_stella else np.nan,
        'GFP-_PGCs': 0 if has_stella else np.nan
    }
    
    # Identify the base gate columns by exact name
    for col in df.columns:
        if col == "Stella+":
            sample_counts['Total_PGCs'] = df[col].sum()
        elif col == "Epi":
            sample_counts['Epi'] = df[col].sum()
        elif col == "GFP+":
            sample_counts['GFP+'] = df[col].sum()
        elif col == "2pos":
            sample_counts['2pos'] = df[col].sum()

    if has_stella:
        sample_counts['2pos_PGCs'] = df["2pos_PGC"].sum()
        sample_counts['GFP+_PGCs_all'] = df["GFP+_PGC_all"].sum()
        sample_counts['GFP+_only_PGCs'] = df["GFP+_only_PGC"].sum()
        sample_counts['GFP-_PGCs'] = df["GFP-_PGC"].sum()

    processed_path = csv_path.with_name(f"{csv_path.stem}_processed.csv")
    df.to_csv(processed_path, index=False)

    summary_data.append(sample_counts)

# Convert the list of dictionaries into a single master DataFrame
summary_df = pd.DataFrame(summary_data)

# Make integers look clean for the count columns
cols_to_convert = summary_df.columns.drop('Sample')
summary_df[cols_to_convert] = summary_df[cols_to_convert].astype('Int64')

# Calculate embryo chimerism (GFP+ / Epi)
# Using a lambda function to safely handle potential DivisionByZero if Epi is 0
summary_df['embryo_chimerism'] = summary_df.apply(
    lambda row: row['GFP+'] / row['Epi']*100 if row['Epi'] > 0 else 0.0, 
    axis=1
)
summary_df['PGC_chimerism'] = summary_df.apply(
    lambda row: np.nan if pd.isna(row['Total_PGCs']) else (
        row['GFP+_only_PGCs'] / row['Total_PGCs']*100 if row['Total_PGCs'] > 0 else 0.0
    ),
    axis=1
)
summary_df['relative_contribution'] = summary_df.apply(
    lambda row: np.nan if pd.isna(row['PGC_chimerism']) else (
        row['PGC_chimerism'] / row['embryo_chimerism'] if row['embryo_chimerism'] > 0 else 0.0
    ),
    axis=1
)
summary_df['2pos_GFP'] = summary_df.apply(
    lambda row: row['2pos'] / row['GFP+']*100 if row['GFP+'] > 0 else 0.0,
    axis=1
)
summary_df['2pos_embryo'] = summary_df.apply(
    lambda row: row['2pos'] / row['Epi']*100 if row['Epi'] > 0 else 0.0,
    axis=1
)

# Export and display the final pooled results
output_path = current_dir / "PGC_GFP_Summary.csv"
summary_df.to_csv(output_path, index=False)

print(f"✅ Successfully pooled {len(summary_df)} samples.")
print(f"💾 Master summary saved to: {output_path.name}\n")
print(summary_df.to_string())
