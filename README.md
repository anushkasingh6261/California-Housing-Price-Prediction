# PriceWise – House Price Prediction

## Project Overview

PriceWise is a Machine Learning project that predicts California house prices using the California Housing dataset. It includes data analysis, model training, model evaluation, and an interactive Streamlit web application for house price prediction.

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

## Week 3 – Building a Streamlit Web Application

### What I implemented

- Built an interactive web application using Streamlit.
- Loaded the trained Random Forest model using Joblib.
- Added input sliders for all eight housing features.
- Generated house price predictions based on user inputs.
- Displayed predicted house prices using Streamlit metrics.
- Visualized house price distributions using a histogram.
- Added input validation to prevent invalid values.
- Handled missing model files with an informative error message.

### App Testing

Tested the application with five different input combinations.

| Test Case | Predicted House Price |
|---|---:|
| Test Case 1 | $242,743 |
| Test Case 2 | $498,875 |
| Test Case 3 | $464,836 |
| Test Case 4 | $393,999 |
| Test Case 5 | Validation warning displayed |

The application successfully generated predictions for valid inputs and displayed a warning for invalid bedroom-to-room values.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Streamlit
- Google Colab

## Project Files

- PriceWise notebook
- `app.py` – Streamlit application
- `price_model.joblib` – Trained Random Forest model
- `requirements.txt` – Project dependencies
- `README.md` – Project documentation

## Conclusion

This project helped me understand regression models, overfitting, cross-validation, feature engineering, model evaluation, and deployment of machine learning models through an interactive web application.

## Live Demo

Try the PriceWise House Price Prediction App:

[Launch PriceWise App](https://california-housing-price-prediction-gzwxe2kump6bk4pspzbdhz.streamlit.app/)

## GitHub Repository

[View Source Code](https://github.com/anushkasingh6261/California-Housing-Price-Prediction)
