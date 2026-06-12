import numpy as np
import pandas as pd
import os

def generate_ukb_mock_data(n_subjects=500, n_nodes=25):
    """Generates synthetic UK Biobank demographic, ECG, and fMRI netmat data."""
    np.random.seed(42)
    
    print("Generating synthetic clinical and autonomic variables...")
    # Simulate clinical variables (Age, Sex, Townsend Deprivation Index)
    clinical_data = pd.DataFrame({
        'eid': np.arange(1000000, 1000000 + n_subjects), # UKB IDs are 7 digits
        'age': np.random.normal(62, 7, n_subjects),
        'sex': np.random.choice([0, 1], n_subjects),
        'bmi': np.random.normal(26.5, 4, n_subjects),
        'townsend_idx': np.random.normal(0, 2, n_subjects),
        'hf_hrv_ms2': np.random.lognormal(mean=3.5, sigma=0.8, size=n_subjects), # Log-normally distributed HRV
        'mean_fd': np.random.lognormal(mean=-1.5, sigma=0.5, size=n_subjects)
    })

    print("Generating synthetic 25-node fMRI partial correlation matrices...")
    # Calculate number of unique edges in a 25x25 matrix
    n_edges = int(n_nodes * (n_nodes - 1) / 2)
    netmats = np.random.normal(0.2, 0.15, (n_subjects, n_edges))

    # Inject the true biological signal: lower HRV (vagal withdrawal) = lower connectivity in specific DMN edges
    # We will target edge 42 and edge 105 for our GLM to "discover" later
    netmats[:, 42] += np.log(clinical_data['hf_hrv_ms2']) * 0.04 
    netmats[:, 105] -= np.log(clinical_data['hf_hrv_ms2']) * 0.03

    netmats_df = pd.DataFrame(netmats, columns=[f'edge_{i}' for i in range(n_edges)])
    netmats_df['eid'] = clinical_data['eid']

    # Merge into a single master dataframe
    master_df = pd.merge(clinical_data, netmats_df, on='eid')
    
    # Save to the data directory
    output_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'synthetic_ukb_data.csv')
    master_df.to_csv(output_path, index=False)
    print(f"Success! Mock dataset with {n_subjects} subjects saved to {output_path}")

if __name__ == "__main__":
    generate_ukb_mock_data()