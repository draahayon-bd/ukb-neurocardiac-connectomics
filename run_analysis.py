import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.multitest import fdrcorrection
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_connectome_pipeline():
    # 1. Setup paths relative to the script location
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'synthetic_ukb_data.csv')
    output_image = os.path.join(base_dir, 'data', 'volcano_plot.png')

    # 2. Load the data
    print(f"Loading dataset from: {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Dataset loaded: {df.shape[0]} subjects, {df.shape[1]} total variables.")

    # 3. Preprocessing and Covariates
    print("\nPreparing variables and covariates...")
    df['log_hf_hrv'] = np.log(df['hf_hrv_ms2'])
    covariates = ['age', 'sex', 'bmi', 'townsend_idx', 'mean_fd']

    for cov in covariates:
        df[f'{cov}_z'] = (df[cov] - df[cov].mean()) / df[cov].std()

    X_cols = ['log_hf_hrv'] + [f'{cov}_z' for cov in covariates]
    X = sm.add_constant(df[X_cols])
    edge_columns = [col for col in df.columns if col.startswith('edge_')]
    
    # 4. Mass Univariate GLM
    print(f"\nRunning OLS regressions across {len(edge_columns)} functional network edges...")
    results_list = []

    for edge in edge_columns:
        y = df[edge]
        model = sm.OLS(y, X).fit()
        results_list.append({
            'edge': edge,
            'beta': model.params['log_hf_hrv'],
            't_stat': model.tvalues['log_hf_hrv'],
            'p_val': model.pvalues['log_hf_hrv']
        })

    results_df = pd.DataFrame(results_list)

    # 5. False Discovery Rate (FDR) Correction
    results_df['fdr_p_val'] = fdrcorrection(results_df['p_val'], alpha=0.05)[1]
    results_df['is_significant'] = results_df['fdr_p_val'] < 0.05
    results_df = results_df.sort_values('fdr_p_val')

    print(f"\nDiscovered {results_df['is_significant'].sum()} significant edges after FDR correction.")
    print("\nTop 5 network edges:")
    print(results_df[['edge', 't_stat', 'p_val', 'fdr_p_val']].head().to_string(index=False))

    # 6. Generate and Save Volcano Plot
    print("\nGenerating volcano plot...")
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_context("paper", font_scale=1.5)
    plt.figure(figsize=(10, 6))

    results_df['neg_log10_fdr'] = -np.log10(results_df['fdr_p_val'])

    sns.scatterplot(
        data=results_df, 
        x='t_stat', 
        y='neg_log10_fdr', 
        hue='is_significant',
        palette={False: 'grey', True: 'red'},
        alpha=0.7,
        s=80,
        legend=False
    )

    threshold = -np.log10(0.05)
    plt.axhline(threshold, color='black', linestyle='--', linewidth=1.5, alpha=0.8)
    plt.text(results_df['t_stat'].min(), threshold + 0.1, 'FDR $p = 0.05$', color='black')

    plt.title('Vagal Tone (HF-HRV) vs. Functional Connectivity', pad=15)
    plt.xlabel('t-statistic (Effect Size)')
    plt.ylabel('$-\log_{10}$(FDR $p$-value)')
    plt.tight_layout()

    plt.savefig(output_image, dpi=300)
    print(f"Plot successfully saved to: {output_image}")

if __name__ == "__main__":
    run_connectome_pipeline()