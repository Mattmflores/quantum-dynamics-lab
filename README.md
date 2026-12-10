# Quantum Dynamics Lab

## Predicting the Reliability of the Rotating-Wave Approximation in Driven Single-Qubit Systems Using Physics-Informed Machine Learning

**Author:** Matthew Flores  
**Institution:** University of North Texas  
**Department:** Physics  
**Project:** Undergraduate Senior Thesis Research  
**Academic Year:** 2026–2027

## Overview

This research investigates the reliability of the rotating-wave approximation (RWA) in an idealized driven single-qubit quantum system.

Analytical and numerical methods are used to examine the influence of driving strength, frequency detuning, and evolution time on quantum state evolution and gate fidelity.

Physics-informed machine learning models are subsequently developed to predict approximation error and are evaluated against conventional trilinear interpolation.

The investigation combines concepts from quantum mechanics, numerical analysis, mathematics, computer science, and data analytics.

## Research Objectives

- Investigate the analytical and numerical evolution of a driven two-level quantum system.
- Evaluate the reliability of the rotating-wave approximation under varying physical conditions.
- Quantify approximation error using average gate infidelity.
- Develop and evaluate physics-informed machine learning models.
- Compare predictive accuracy, classification reliability, computational efficiency, and storage requirements against conventional interpolation.

## Research Methodology

1. Theoretical foundations and mathematical derivations.
2. Analytical investigation of driven single-qubit dynamics.
3. Numerical integration of the time-dependent Schrodinger equation.
4. Numerical convergence and physical consistency verification.
5. Computational dataset generation.
6. Exploratory data analysis and feature engineering.
7. Supervised machine learning and model optimization.
8. Independent comparative model evaluation.
9. Computational benchmarking.
10. Model export and reproducibility verification.

## Dataset

The computational dataset consists of 83,325 observations obtained from 825 distinct physical trajectories.

| Dataset | Trajectories | Observations |
|---|---:|---:|
| Training | 625 | 63,125 |
| Validation | 100 | 10,100 |
| Testing | 100 | 10,100 |
| Total | 825 | 83,325 |

The datasets are partitioned by physical trajectory to prevent observations from the same trajectory from appearing in different dataset partitions.

### Physical Parameter Domain

All physical parameters are dimensionless.

| Parameter | Minimum | Maximum |
|---|---:|---:|
| Driving Strength (g) | 0.02 | 1.00 |
| Frequency Detuning (delta) | -0.30 | 0.30 |
| Evolution Time (tau) | 0.00 | 50.00 |

## Principal Findings

The optimized Gradient Boosting regression model obtained the following results using the independent testing dataset:

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error | 0.00466109 |
| Root Mean Squared Error | 0.00810111 |
| Coefficient of Determination | 0.99535954 |
| MAE Reduction Relative to Trilinear Interpolation | 29.49% |
| RMSE Reduction Relative to Trilinear Interpolation | 37.14% |

Additional findings include:

- Phase-enhanced feature engineering reduced the independent testing MAE of the preliminary Gradient Boosting model by approximately 73.15%.
- Machine learning demonstrated greater predictive accuracy under moderate and strong driving conditions and at longer evolution times.
- Conventional interpolation demonstrated greater predictive accuracy under weaker driving conditions and at shorter evolution times.
- Classification reliability varied depending upon the required gate fidelity.
- Conventional interpolation demonstrated substantially greater computational and storage efficiency.
- All ten model export verification checks passed.

The results suggest that machine learning can serve as a supplementary approach for predicting approximation error but do not support the universal replacement of conventional interpolation.

## Repository Structure

    quantum-dynamics-lab/
    ├── Data/
    ├── Figures/
    │   ├── 01_Analytical/
    │   ├── 02_Numerical/
    │   ├── 03_Dataset/
    │   ├── 04_EDA/
    │   ├── 05_MachineLearning/
    │   └── 06_ModelEvaluation/
    ├── Models/
    ├── Research/
    │   ├── SingleQubitDynamics.ipynb
    │   └── backfill_research_exports.py
    ├── Results/
    │   ├── 00_Environment/
    │   ├── 01_Analytical/
    │   ├── 02_Numerical/
    │   ├── 03_Dataset/
    │   ├── 04_EDA/
    │   ├── 05_MachineLearning/
    │   ├── 06_ModelEvaluation/
    │   └── 07_ModelExport/
    ├── AI_DISCLOSURE.md
    ├── environment.yml
    └── README.md

## Research Resources

- [Computational Research Notebook](Research/SingleQubitDynamics.ipynb)
- [Generated Datasets](Data/)
- [Research Figures](Figures/)
- [Quantitative Results](Results/)
- [Exported Predictive Models](Models/)
- [Model Metadata](Models/model_metadata.json)
- [Final Evaluation Protocol](Results/05_MachineLearning/final_evaluation_protocol.json)
- [Independent Regression Results](Results/06_ModelEvaluation/02_independent_regression_performance.csv)
- [Independent Classification Results](Results/06_ModelEvaluation/06_independent_classification_performance.csv)
- [Computational Benchmarks](Results/06_ModelEvaluation/17_computational_benchmark_summary.csv)

The repository currently contains 58 exported research figures and 133 CSV result files.

## Computational Environment

The research was implemented using Python and Jupyter Notebook with the following primary scientific libraries:

- NumPy
- SciPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

### Environment Setup

    conda env create -f environment.yml
    conda activate quantum-dynamics
    jupyter notebook Research/SingleQubitDynamics.ipynb

### Reproducibility

The notebook contains the mathematical foundations, computational implementations, evaluation methodologies, and research findings.

A complete execution of the notebook reproduces the computational workflow, including dataset generation and machine learning training. Execution time and minor numerical differences may vary depending upon the computational environment.

The existing notebook outputs and exported resources can be inspected without repeating model training.

To regenerate the supplemental analytical, numerical, and exploratory research exports using the existing datasets, run:

    python Research/backfill_research_exports.py

## Limitations

This research is restricted to an idealized driven two-level quantum system.

Environmental interactions, decoherence, measurement uncertainty, and hardware imperfections are not included in the mathematical model.

The investigated gate infidelity represents the discrepancy between approximate and numerical quantum evolution rather than experimentally measured hardware gate error.

The predictive models have not been validated outside the investigated physical parameter domain or against physical quantum hardware.

## Future Work

Potential extensions of this investigation include:

- Experimental investigation using physical quantum hardware.
- Development of an interactive iOS application for visualizing single-qubit dynamics.
- Comparison with additional numerical approximation methods.
- Investigation of alternative physics-informed predictive approaches.

## Artificial Intelligence Assistance

Artificial intelligence assistance is documented separately in the [AI Disclosure](AI_DISCLOSURE.md).

## Academic References

The theoretical foundations, scientific literature, and computational references associated with the investigation are documented within the [research notebook](Research/SingleQubitDynamics.ipynb).

## Project Status

| Research Component | Status |
|---|---|
| Theoretical Investigation | Complete |
| Analytical and Numerical Investigation | Complete |
| Dataset Generation | Complete |
| Machine Learning Development | Complete |
| Independent Model Evaluation | Complete |
| Computational Benchmarking | Complete |
| Model Export and Verification | Complete |
| Formal Thesis Paper | Pending |
| Mobile Application | Future Work |
| Quantum Hardware Validation | Future Work |
