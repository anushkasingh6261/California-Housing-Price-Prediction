# PriceWise – House Price Prediction

## Project Overview
PriceWise is a Machine Learning project that predicts California house prices using the California Housing dataset.

## Week 1 – Exploratory Data Analysis and Linear Regression
- Loaded and explored the California Housing dataset.
- Performed Exploratory Data Analysis (EDA).
- Visualized relationships between housing features and prices.
- Trained a Linear Regression model.
- Compared model performance with a baseline.

## Week 2 – Better Models and Avoiding Overfitting

### What I implemented
- Decision Tree Regressor.
- Random Forest Regressor.
- Overfitting analysis using different tree depths.
- 5-fold cross-validation.
- Feature engineering using Bedroom-to-Room Ratio.
- Feature importance visualization.
- Model saving using Joblib.

### Overfitting Analysis

Experimented with Decision Tree maximum depths of 3, 5, 10 and 20.

At depth 20, training error decreased significantly while testing error increased compared to depth 10, indicating overfitting.

### Model Comparison

| Model | Cross-validation MAE |
|---|---:|
| Linear Regression | 0.5291 |
| Decision Tree | 0.4233 |
| Random Forest | 0.3479 |

### Feature Engineering

Created a new feature called `Bedroom_Room_Ratio` using `AveBedrms / AveRooms`.

The new feature slightly increased the cross-validation MAE, so the original Random Forest was retained.

### Final Model Performance

- Best Model: Random Forest Regressor
- Final Test MAE: 0.3459
- Week 1 Linear Regression Test MAE: 0.5332

### Model Saving

Saved the trained model as `price_model.joblib` using Joblib and successfully loaded it to generate predictions.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Google Colab

## Project Files
- PriceWise notebook
- price_model.joblib
- README.md

## Conclusion

This project helped me understand regression models, overfitting, cross-validation, feature engineering and model evaluation while improving house price prediction performance.
