# IMPACT: ImmunoMetabolic Profiling Analysis and Classification Tool

This repository contains the data, features, and analysis code for the IMPACT framework, as detailed in the publication **"Systemic immunometabolic profiling classifies cisplatin sensitivity states using interpretable machine learning"**. 

## Overview
The ImmunoMetabolic Profiling Analysis and Classification Tool (IMPACT) is an interpretable machine learning pipeline designed to map systemic immunometabolic profiles. The framework provides a certain level of interpretability into systemic biological processes, successfully classifying cisplatin-sensitive (CS) versus cisplatin-resistant (CR) lung adenocarcinoma tumors, as well as distinguishing cancer from noncancer states. 

## Dataset Description
The dataset quantifies a total of 41 systemic immunometabolic features from a syngeneic orthotopic mouse model. 
* **Serum Amino Acids:** 25 distinct circulating amino acids.
* **Immune Cell Populations:** 16 flow cytometry-derived immune cell features.
* **Cell Types Assessed:** Regulatory T cells (Tregs), CD8+ effector T cells, Myeloid-derived suppressor cells (MDSC), and Natural killer (NK) cells.
* **Organs Profiled:** Left lung (LLG), mediastinal lymph node (MLN), spleen (SP), and bone marrow (BM).

## The IMPACT Workflow
IMPACT is built on a two-step machine learning workflow designed to prevent algorithmic artifacts and ensure that the selected features reflect genuine, reproducible physiological structures.

* **Step 1: Initial Modeling & Ranking:** Four supervised machine learning models—Gradient Boosting (GB), Extreme Gradient Boosting (XGB), Logistic Regression (LR), and Random Forest (RF)—are trained on the full 41-feature dataset to rank immunometabolic variables by their importance.
* **Step 2: Recursive Feature Elimination (RFE):** RFE is applied to iteratively remove the lowest-ranked features, continuously retraining the models until an optimal, reduced set of discriminators is identified based on the highest Area Under the Curve (AUC).

## Key Findings
* **Cisplatin Sensitivity Classification (CS vs. CR):** The reduced Random Forest model achieved high discrimination accuracy with an AUC of 0.950. The most stable features driving this classification were bone marrow MDSCs and serum glutamine.
* **Cancer Detection (Cancer vs. No Cancer):** The framework similarly achieved an AUC of 0.955 in classifying cancer presence. The dominant predictive markers were left lung MDSCs and phosphoserine. 

## Software Requirements
All models and statistical tests were executed in the R environment (version 4.3.2). 
* **Primary R Packages required:** `missForest`, `caret`, `dplyr`, `pROC`, `randomForest`, `xgboost`, `gbm`, `PRROC`, and `vip`.

## Reference
Kim, E.Y., Lim, D.C., Wang, Y., Kim, E.Q., Wu, C., Paul, A., Chen, C.-B., & Wangpaichitr, M. (2026). Systemic immunometabolic profiling classifies cisplatin sensitivity states using interpretable machine learning. *iScience*, 29, 115037.

## Contact & Laboratory
For further information, raw files, or code requests, please reach out to the corresponding authors:
* **Diane C. Lim:** diane.lim@va.gov
* **Cheng-Bang Chen:** cxc1920@miami.edu (CBlab, Department of Industrial and Systems Engineering, University of Miami)
