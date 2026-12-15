# California Housing Price Prediction 🏠

## 📌 Project Overview
This project focuses on predicting median house prices in California using Machine Learning. It uses the California Housing dataset and Linear Regression to estimate house values based on different housing and demographic features.

## 🎯 Objective
- Explore and understand the California Housing dataset.
- Perform Exploratory Data Analysis (EDA).
- Visualize relationships between housing features and prices.
- Build a baseline model.
- Train a Linear Regression model.
- Evaluate and compare model performance.

## 📊 Dataset Description
The California Housing dataset contains:
- 20,640 instances (rows).
- 8 numerical input features.
- 1 target variable (`MedHouseVal`).

### Features
| Feature | Description |
|---|---|
| MedInc | Median income in block group |
| HouseAge | Median house age |
| AveRooms | Average rooms per household |
| AveBedrms | Average bedrooms per household |
| Population | Block group population |
| AveOccup | Average household members |
| Latitude | Block group latitude |
| Longitude | Block group longitude |

**Target:** `MedHouseVal` – Median house value, expressed in units of $100,000.

## 🛠️ Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

## ⚙️ Project Workflow
1. Imported the required Python libraries.
2. Loaded the California Housing dataset.
3. Explored the dataset using Pandas.
4. Performed Exploratory Data Analysis using histograms and scatter plots.
5. Split the dataset into training and testing sets (80:20).
6. Created a baseline model using the average training house price.
7. Trained a Linear Regression model.
8. Evaluated the model using MAE, RMSE and R² score.
9. Visualized actual vs predicted house prices.

## 📈 Model Evaluation Results

| Evaluation Metric | Result |
|---|---:|
| Baseline MAE | 0.9061 |
| Linear Regression MAE | 0.5332 |
| RMSE | 0.7456 |
| R² Score | 0.5758 |

### Result Analysis
The Linear Regression model achieved a lower MAE than the baseline model.

The model's average absolute prediction error is approximately $53,320.

The R² score of 0.5758 indicates that the model explains approximately 57.6% of the variation in house prices.

## 📌 Conclusion
This project helped me understand the fundamentals of Regression, Exploratory Data Analysis, model training and model evaluation.

Linear Regression performed better than the simple average-price baseline, demonstrating that the model learned useful patterns from the dataset.

## ⚠️ Dataset Limitation
House values in the dataset are capped at $500,000. This can limit the model's ability to predict prices for higher-valued properties.

## 👩‍💻 Author
Anushka Singh
