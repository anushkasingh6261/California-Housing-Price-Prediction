import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="PriceWise | House Price Prediction", page_icon="🏡", layout="centered")
st.title("🏡 PriceWise: House Price Prediction")
st.write("Enter the details of a California housing district to estimate its median house value using a trained Random Forest model.")

MODEL_PATH = Path(__file__).resolve().parent / "price_model.joblib"
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_housing_data():
    housing = fetch_california_housing(as_frame=True)
    data = housing.frame
    X = data.drop(columns=["MedHouseVal"])
    y = data["MedHouseVal"]
    X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, y


try:
    X_train, house_prices = load_housing_data()
except Exception as exc:
    st.error(f"Could not load the California Housing dataset. Check your internet connection. Details: {exc}")
    st.stop()

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Place `price_model.joblib` in the same folder as `app.py`, then restart the app.")
    st.stop()
except Exception as exc:
    st.error(f"The trained model could not be loaded: {exc}")
    st.stop()

model_features = list(getattr(model, "feature_names_in_", FEATURES))
if model_features != FEATURES:
    st.error(f"Feature mismatch. The app uses {FEATURES}, but the model expects {model_features}.")
    st.stop()

defaults = X_train[FEATURES].median()

st.subheader("Enter House Details")
st.caption("Adjust the sliders below. The prediction updates automatically.")

col1, col2 = st.columns(2)

with col1:
    med_inc = st.slider("Median Income (in $10,000s)", float(X_train["MedInc"].min()), float(X_train["MedInc"].max()), float(defaults["MedInc"]))
    house_age = st.slider("House Age (years)", float(X_train["HouseAge"].min()), float(X_train["HouseAge"].max()), float(defaults["HouseAge"]))
    ave_rooms = st.slider("Average Rooms per Household", float(X_train["AveRooms"].min()), float(X_train["AveRooms"].max()), float(defaults["AveRooms"]))
    ave_bedrms = st.slider("Average Bedrooms per Household", float(X_train["AveBedrms"].min()), float(X_train["AveBedrms"].max()), float(defaults["AveBedrms"]))

with col2:
    population = st.slider("Population", float(X_train["Population"].min()), float(X_train["Population"].max()), float(defaults["Population"]))
    ave_occup = st.slider("Average Occupancy", float(X_train["AveOccup"].min()), float(X_train["AveOccup"].max()), float(defaults["AveOccup"]))
    latitude = st.slider("Latitude", float(X_train["Latitude"].min()), float(X_train["Latitude"].max()), float(defaults["Latitude"]))
    longitude = st.slider("Longitude", float(X_train["Longitude"].min()), float(X_train["Longitude"].max()), float(defaults["Longitude"]))

# Match the exact feature names and order used when training the model.
input_data = pd.DataFrame(
    [[med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup, latitude, longitude]],
    columns=FEATURES
)

st.subheader("House Price Prediction")

if ave_bedrms > ave_rooms:
    st.warning("Average bedrooms cannot exceed average rooms. Adjust the values to see a prediction.")
else:
    try:
        prediction = float(model.predict(input_data)[0])
        predicted_price = prediction * 100_000

        st.metric("Estimated Median House Value", f"${predicted_price:,.0f}")
        st.caption(f"Model output: {prediction:.4f} (in units of $100,000)")

        st.subheader("House Price Distribution")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(house_prices, bins=50, edgecolor="black")
        ax.axvline(prediction, linestyle="--", linewidth=2, label=f"Your prediction: ${predicted_price:,.0f}")
        ax.set_title("Distribution of California House Values")
        ax.set_xlabel("Median House Value (in $100,000)")
        ax.set_ylabel("Number of Districts")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("View input values sent to the model"):
            st.dataframe(input_data, use_container_width=True)

    except Exception as exc:
        st.error(f"Prediction could not be generated: {exc}")

st.divider()
st.caption("PriceWise | House Price Prediction App | SkillMe ML Internship — Week 3")
