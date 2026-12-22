# Machine Learning Mini-Projects

This [Jupyter notebook](CSC8111-CSC8635_2026.ipynb) compares supervised learning methods for two prediction tasks. Each study covers data exploration, preprocessing, hyperparameter tuning and evaluation on held-out data.

## Road traffic injury classification

Logistic Regression and Random Forest predict six recorded injury categories from 100,959 FARS records. Grouped cross-validation keeps exact duplicates together. Random Forest narrowly led on test macro F1 (0.3786 vs. 0.3764), while Logistic Regression achieved higher balanced accuracy (45.80% vs. 45.19%).

## Bacterial growth regression

K-Nearest Neighbours and Extra Trees predict two growth-curve parameters from 19,992 experimental records. Extra Trees performed best on both targets, with test R² scores of 0.9802 for `a` and 0.9790 for `mu`. Prediction errors were larger for the highest observed values.
