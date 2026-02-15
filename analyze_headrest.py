import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from itertools import combinations
from statsmodels.stats.multitest import multipletests

# Load the CSV file
df = pd.read_csv(r"C:\Users\JosephMiller\Desktop\New Headrest Data Organized\headrest_gforce2.csv")

# Preview the dataset
print(df.head())
print(df.isnull().sum())
print(df.describe())

# Boxplot visualization
plt.figure(figsize=(10, 6))
sns.boxplot(data=df)
plt.xlabel("Headrest Condition")
plt.ylabel("Acceleration (g-force)")
plt.title("Comparison of Acceleration Across Headrest Conditions")
plt.show()

# Perform ANOVA while handling NaNs (listwise deletion per group)
valid_data = [df[condition].dropna() for condition in df.columns]
anova_result = stats.f_oneway(*valid_data)
print(f"ANOVA F-statistic: {anova_result.statistic}, p-value: {anova_result.pvalue}")

# If ANOVA is significant, perform Tukey’s HSD test
if anova_result.pvalue < 0.05:
    melted_df = df.melt(var_name="Headrest Condition", value_name="Acceleration").dropna()
    tukey_results = pairwise_tukeyhsd(melted_df["Acceleration"], melted_df["Headrest Condition"], alpha=0.05)
    
    # Convert Tukey results to DataFrame and round p-adj to 6 decimal places
    tukey_summary = pd.DataFrame(tukey_results.summary().data[1:], columns=tukey_results.summary().data[0])
    tukey_summary['p-adj'] = tukey_summary['p-adj'].astype(float).round(6)
    
    # Reorder rows to prioritize "No Headrest" comparisons
    tukey_summary = tukey_summary.sort_values(by=['group1', 'group2'], key=lambda x: x != 'No Headrest')
    print(tukey_summary)
    
    tukey_results.plot_simultaneous()
    plt.show()

    # Save results to Excel
    tukey_summary.to_excel(r"C:\Users\JosephMiller\Desktop\tukey_results.xlsx", index=False)

# Perform pairwise t-tests with Bonferroni correction
pairs = list(combinations(df.columns, 2))
t_test_results = []

for cond1, cond2 in pairs:
    data1, data2 = df[cond1].dropna(), df[cond2].dropna()
    t_stat, p_val = stats.ttest_ind(data1, data2, equal_var=False)  # Welch’s t-test for robustness
    t_test_results.append([cond1, cond2, t_stat, p_val])

# Convert to DataFrame
t_test_df = pd.DataFrame(t_test_results, columns=['group1', 'group2', 't-stat', 'p-val'])

# Apply Bonferroni correction
t_test_df['p-val-bonferroni'] = multipletests(t_test_df['p-val'], method='bonferroni')[1]
#t_test_df['p-val-bonferroni'] = t_test_df['p-val-bonferroni'].round(6)  # Round adjusted p-values to 6 decimal places

# Print t-test results
print("Pairwise t-test results:")
print(t_test_df)

# Save to Excel
t_test_df.to_excel(r"C:\Users\JosephMiller\Desktop\t_test_results.xlsx", index=False)

print("Analysis complete! Results saved to Excel.")
