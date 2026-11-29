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

    has_pgc = "PGC" in df.columns

    if has_pgc:
        # Identify GFP+ and GFP- PGCs directly from the three gate columns
        df["GFP+_PGC"] = (
            (df["PGC"] == 1) & (df["GFP+"] == 1)
        ).astype(int)
        df["GFP-_PGC"] = (
            (df["PGC"] == 1) & (df["GFP+"] == 0)
        ).astype(int)
    
    # Initialize the dictionary WITHOUT Total_Cells
    sample_counts = {
        'Sample': sample_name, 
        'Epi': df["Epi"].sum(),
        'GFP+': df["GFP+"].sum(),
        'Total_PGCs': df["PGC"].sum() if has_pgc else np.nan,
        'GFP+_PGCs': 0 if has_pgc else np.nan,
        'GFP-_PGCs': 0 if has_pgc else np.nan
    }

    if has_pgc:
        sample_counts['GFP+_PGCs'] = df["GFP+_PGC"].sum()
        sample_counts['GFP-_PGCs'] = df["GFP-_PGC"].sum()

    processed_path = csv_path.with_name(f"{csv_path.stem}_processed.csv")
    df.to_csv(processed_path, index=False)

    summary_data.append(sample_counts)

# Convert the list of dictionaries into a single master DataFrame
summary_df = pd.DataFrame(summary_data)

# Make integers look clean for the count columns
cols_to_convert = summary_df.columns.drop('Sample')
summary_df[cols_to_convert] = summary_df[cols_to_convert].astype('Int64')

# Calculate chimerism (GFP+ / Epi)
# Using a lambda function to safely handle potential DivisionByZero if Epi is 0
summary_df['chimerism'] = summary_df.apply(
    lambda row: row['GFP+'] / row['Epi']*100 if row['Epi'] > 0 else 0.0, 
    axis=1
)
summary_df['PGC_chimerism'] = summary_df.apply(
    lambda row: np.nan if pd.isna(row['Total_PGCs']) else (
        row['GFP+_PGCs'] / row['Total_PGCs']*100 if row['Total_PGCs'] > 0 else 0.0
    ),
    axis=1
)
summary_df['relative_contribution'] = summary_df.apply(
    lambda row: np.nan if pd.isna(row['PGC_chimerism']) else (
        row['PGC_chimerism'] / row['chimerism'] if row['chimerism'] > 0 else 0.0
    ),
    axis=1
)

# Export and display the final pooled results
output_path = current_dir / "PGC_GFP_Summary.csv"
summary_df.to_csv(output_path, index=False)

print(f"✅ Successfully pooled {len(summary_df)} samples.")
print(f"💾 Master summary saved to: {output_path.name}\n")
print(summary_df.to_string())
