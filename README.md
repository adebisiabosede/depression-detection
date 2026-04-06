# Explainable Depression Detection in Reddit Posts

MSc Data Science Final Project (7PAM2002) — University of Hertfordshire, 2025/2026

## Overview

This project builds a machine learning pipeline to detect depression in Reddit posts and explain what linguistic features drive each prediction. Six classifiers (Logistic Regression, Decision Tree, SVM, Random Forest, XGBoost, and a Keras neural network) are trained on TF-IDF features combined with handcrafted psycholinguistic variables. SHAP and LIME are used for post-hoc explainability.

## Repository Structure

```
├── data/
│   ├── data_to_be_cleansed.csv              # Dataset 1: multi-class Reddit mental health data (5,957 posts)
│   └── depression_dataset_reddit_cleaned.csv # Dataset 2: binary depression dataset (7,731 posts)
├── figures/                                  # All generated plots and visualisations
├── eda.ipynb                                 # Exploratory data analysis notebook
├── modelling.ipynb                           # Model training, evaluation, SHAP & LIME explainability
├── results.json                              # Model performance metrics
├── Project_Proposal_Depression_Detection.docx # Original project proposal
├── Final_Project_Report_Adebisi.docx         # Final project report
└── Slides.pptx                               # Presentation slides
```

## How to Run

Both notebooks are designed to run on **Google Colab**.

### EDA Notebook (`eda.ipynb`)
1. Upload to Google Colab
2. Upload both CSV files from `data/` when prompted
3. Run all cells — generates EDA figures in `figures/`

### Modelling Notebook (`modelling.ipynb`)
1. Upload to Google Colab
2. Upload `depression_dataset_reddit_cleaned.csv` when prompted
3. Run all cells — trains models, generates results and explainability figures
4. The notebook will download `results.json` and `figures.zip` at the end

### Dependencies

All packages are available on Colab by default except:
```
pip install wordcloud shap lime xgboost
```
These are installed automatically by the notebooks.

## Key Results

| Model | Accuracy | F1 Score | AUC |
|-------|----------|----------|-----|
| Logistic Regression | 0.968 | 0.967 | 0.989 |
| Decision Tree | 0.969 | 0.968 | 0.967 |
| SVM | 0.962 | 0.960 | 0.987 |
| Random Forest | 0.969 | 0.968 | 0.993 |
| XGBoost | 0.968 | 0.967 | 0.988 |
| Keras (Neural Net) | 0.957 | 0.957 | 0.989 |
| **Random Forest (Tuned)** | **0.970** | **0.969** | **0.993** |

## Datasets

- **Dataset 1**: [Reddit Mental Health Data](https://www.kaggle.com/datasets/neelghoshal/reddit-mental-health-data) (Ghoshal, 2023)
- **Dataset 2**: [Depression Reddit Cleaned](https://www.kaggle.com/datasets/infamouscoder/depression-reddit-cleaned) (InfamousCoder, 2022)

## Author

Adebisi Abosede Racheal — MSc Data Science, University of Hertfordshire
