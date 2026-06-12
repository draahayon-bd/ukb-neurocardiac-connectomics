# Connectomic Brain-Heart Axis: Vagal Tone and Functional Decoupling

## Overview
This repository contains a highly automated, mass-univariate general linear model (GLM) pipeline designed to investigate the longitudinal dynamics of the heart-brain axis. Specifically, this computational architecture is built to process large-scale multimodal data (e.g., UK Biobank) to map how peripheral autonomic dysfunction—specifically vagal withdrawal—predicts early microstructural brain aging and default mode network (DMN) decoupling.

**Note:** To comply with data use agreements, this repository is currently populated with a validated synthetic dataset structurally identical to the UK Biobank resting-state fMRI (`netmats`) and ECG derived phenotypes. The pipeline is fully scalable and ready for immediate deployment on secure institutional servers containing the raw cohorts.

## Clinical Hypothesis
Diminished resting baseline vagal tone, proxied by High-Frequency Heart Rate Variability (HF-HRV, 0.15–0.40 Hz), serves as a predictive biomarker for central connectomic degradation, independent of standard cardiovascular and socioeconomic risk factors.

## Computational Methodology
1. **Data Integration:** Merges 25-node partial correlation functional connectivity matrices with scalar autonomic indices and demographic data.
2. **Deconfounding:** Controls for systemic physiological and socioeconomic variance, regressing out:
   - Age
   - Sex
   - Body Mass Index (BMI)
   - Townsend Deprivation Index
3. **Statistical Modeling:** Executes a mass-univariate Ordinary Least Squares (OLS) regression across all unique network edges (300 connections).
4. **Correction:** Implements Benjamini-Hochberg False Discovery Rate (FDR) correction to rigorously account for multiple comparisons.

## Data Provenance & Simulation Strategy
To comply with UK Biobank data use and non-disclosure agreements, this repository does not contain human subjects data. Instead, it utilizes `scripts/generate_mock_data.py` to synthesize a 500-subject cohort that structurally mirrors the true UKB Data Dictionary:
* **Autonomic Indices:** Simulates log-normally distributed High-Frequency Heart Rate Variability (mirroring derived metrics from UKB Field 20205: Resting ECG).
* **Demographics/Covariates:** Generates normative distributions for Age, Sex, BMI, and the Townsend Deprivation Index (UKB Field 189).
* **Connectomics:** Synthesizes 25-node functional connectivity partial correlation matrices (mirroring UKB Field 25753: resting-state fMRI netmats), deliberately injecting a controlled covariant signal into specific edges to validate the mass-univariate GLM's detection capability.

## Simulated Results
The pipeline successfully isolates significant functional connectivity correlates of log-transformed HF-HRV. 

*Top highly significant edges (FDR p < 0.05):*
* `edge_42`: t = 5.37, p < 0.001
* `edge_171`: t = -3.66, p < 0.05

*(See `data/volcano_plot.png` for the mass-univariate significance distribution).*

## Technical Stack
* `pandas` / `numpy`: Data vectorization and matrix manipulation.
* `statsmodels`: OLS regression and FDR correction algorithms.
* `scikit-learn`: Predictive modeling framework integration.
* `matplotlib` / `seaborn`: Publication-grade data visualization.

## Pipeline Execution
To run the automated analysis on the synthetic cohort:
```bash
python scripts/run_analysis.py
