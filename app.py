import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="PriceWise | House Price Predictor", page_icon="🏡", layout="wide")
st.title("🏡 PriceWise: House Price Prediction")
st.write("Estimate the median house value of a California district using a trained Random Forest model.")
st.caption("This is an ML estimate based on the California Housing dataset, not a property valuation.")

MODEL_PATH = Path(__file__).resolve().parent / "price_model.joblib"
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]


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
    X_train, all_prices = load_housing_data()
except Exception as exc:
    st.error(f"Could not load the California Housing dataset. Check your internet connection and try again. Details: {exc}")
    st.stop()

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Place `price_model.joblib` in the same folder as `app.py`, then restart the app.")
    st.stop()
except Exception as exc:
    st.error(f"The model could not be loaded: {exc}")
    st.stop()

model_features = list(getattr(model, "feature_names_in_", FEATURES))
if model_features != FEATURES:
    st.error(f"Feature mismatch. This app uses {FEATURES}, but the model expects {model_features}.")
    st.stop()

st.subheader("Enter the house and district details")
st.info("Adjust the sliders. The prediction updates automatically. Feature limits come from the Week 2 training split.")

defaults = X_train[FEATURES].median().to_dict()
c1, c2 = st.columns(2)

with c1:
    med_inc = st.slider("Median income (in $10,000s)", float(X_train.MedInc.min()), float(X_train.MedInc.max()), float(defaults["MedInc"]))
    house_age = st.slider("Median house age (years)", float(X_train.HouseAge.min()), float(X_train.HouseAge.max()), float(defaults["HouseAge"]))
    ave_rooms = st.slider("Average rooms per household", float(X_train.AveRooms.min()), float(X_train.AveRooms.max()), float(defaults["AveRooms"]))
    ave_bedrms = st.slider("Average bedrooms per household", float(X_train.AveBedrms.min()), float(X_train.AveBedrms.max()), float(defaults["AveBedrms"]))

with c2:
    population = st.slider("Block group population", float(X_train.Population.min()), float(X_train.Population.max()), float(defaults["Population"]))
    ave_occup = st.slider("Average household occupancy", float(X_train.AveOccup.min()), float(X_train.AveOccup.max()), float(defaults["AveOccup"]))
    latitude = st.slider("Latitude", float(X_train.Latitude.min()), float(X_train.Latitude.max()), float(defaults["Latitude"]))
    longitude = st.slider("Longitude", float(X_train.Longitude.min()), float(X_train.Longitude.max()), float(defaults["Longitude"]))

if ave_bedrms > ave_rooms:
    st.warning("Average bedrooms cannot exceed average rooms. Adjust the values to see a prediction.")
else:
    input_df = pd.DataFrame(
        [[med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup, latitude, longitude]],
        columns=FEATURES
    )
    try:
        prediction = float(model.predict(input_df)[0])
        st.subheader("Prediction result")
        st.metric("Estimated median house value", f"${prediction * 100_000:,.0f}")
        st.caption(f"Model output: {prediction:.4f} (in units of $100,000).")

        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.hist(all_prices, bins=50, edgecolor="black")
        ax.axvline(prediction, linestyle="--", linewidth=2, label=f"Your prediction: {prediction:.2f}")
        ax.set_title("California House Value Distribution")
        ax.set_xlabel("Median house value (in $100,000)")
        ax.set_ylabel("Number of districts")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("View the exact model input"):
            st.dataframe(input_df, use_container_width=True)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.caption("PriceWise | Week 3 internship milestone — Streamlit deployment of the Week 2 Random Forest model.")
