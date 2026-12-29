# 🏡 PriceWise – House Price Prediction

## Project Overview

PriceWise is a Machine Learning project that predicts California house prices using the California Housing dataset. It includes data analysis, model training, model evaluation, and an interactive Streamlit web application for house price prediction.

The application allows users to estimate the value of a house and compare the predicted prices of two different houses.

## Week 1 – Exploratory Data Analysis and Linear Regression

### What I implemented

- Loaded and explored the California Housing dataset.
- Performed Exploratory Data Analysis (EDA).
- Visualized relationships between housing features and prices.
- Trained a Linear Regression model.
- Compared model performance with a baseline.

### Week 1 Model Performance

| Metric | Result |
|---|---:|
| Baseline MAE | 0.9061 |
| Linear Regression MAE | 0.5332 |
| RMSE | 0.7456 |
| R² Score | 0.5758 |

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

Created a new feature called `Bedroom_Room_Ratio` using:

`AveBedrms / AveRooms`

The new feature slightly increased the cross-validation MAE, so the original Random Forest model was retained.

### Final Model Performance

- **Best Model:** Random Forest Regressor
- **Final Test MAE:** 0.3459
- **Week 1 Linear Regression Test MAE:** 0.5332

### Model Saving

Saved the trained model as `price_model.joblib` using Joblib and successfully loaded it to generate predictions.

## Week 3 – Building a Streamlit Web Application

### What I implemented

- Built an interactive web application using Streamlit.
- Loaded the trained Random Forest model using Joblib.
- Added input sliders for all eight California Housing features.
- Implemented Single House Prediction to estimate an individual property's value.
- Implemented Compare Two Houses to compare the predicted values of two properties.
- Displayed predicted house prices using Streamlit metrics.
- Visualized California house price distributions using a histogram.
- Displayed prediction markers on the histogram.
- Added input validation to prevent invalid bedroom-to-room values.
- Handled missing model files with informative error messages.
- Used Streamlit caching to improve model and dataset loading efficiency.

### Application Modes

#### 1. Single House Prediction

Users can adjust eight housing features and receive an estimated median house value along with its position in the price distribution.

#### 2. Compare Two Houses

Users can enter details for two houses, compare their estimated prices, and view the price difference between them.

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

## Application Screenshots

### Single House Prediction

![Single House Inputs](screenshots/single_inputs.png)

![Single House Result](screenshots/single_result.png)

### Compare Two Houses

![Comparison Inputs](screenshots/compare_inputs.png)

![Comparison Results](screenshots/compare_result.png)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Streamlit
- Google Colab

## Project Structure

```text
PriceWise/
│
├── app.py
├── price_model.joblib
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── single_inputs.png
    ├── single_result.png
    ├── compare_inputs.png
    └── compare_result.png
```

## Conclusion

This project helped me understand regression models, overfitting, cross-validation, feature engineering, model evaluation, and deployment of machine learning models through an interactive web application.

Through three weeks of development, I progressed from exploring the dataset and training regression models to building and deploying an interactive house price prediction application.

## Live Demo

Try the PriceWise House Price Prediction App:

[🚀 Launch PriceWise App](https://california-housing-price-prediction-gzwxe2kump6bk4pspzbdhz.streamlit.app/)

## GitHub Repository

[View Source Code](https://github.com/anushkasingh6261/California-Housing-Price-Prediction)
