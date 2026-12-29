
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


# ==================================
# PAGE CONFIGURATION
# ==================================

st.set_page_config(
    page_title="PriceWise | House Price Predictor",
    page_icon="🏡",
    layout="wide"
)


# ==================================
# HEADER
# ==================================

st.title("🏡 PriceWise")
st.header("Find Your Home's Worth.")

st.write(
    "Intelligent house price estimation powered by "
    "your Random Forest Machine Learning model."
)

st.caption(
    "Estimates are based on the California Housing dataset, "
    "not professional property valuations."
)

st.divider()


# ==================================
# SIDEBAR
# ==================================

with st.sidebar:

    st.title("🏡 PriceWise")

    st.write("Smart House Price Predictor")

    st.divider()

    st.subheader("About")

    st.write(
        "PriceWise uses Machine Learning "
        "to estimate California house values."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("🌲 Random Forest Regressor")
    st.write("📊 California Housing Dataset")
    st.write("⚙️ 8 Input Features")


# ==================================
# PREDICTION MODE
# ==================================

mode = st.radio(
    "Select Prediction Mode",
    [
        "Single House Prediction",
        "Compare Two Houses"
    ],
    horizontal=True
)


# ==================================
# MODEL CONFIGURATION
# ==================================

MODEL_PATH = Path(__file__).resolve().parent / "price_model.joblib"

FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
]


# ==================================
# LOAD MODEL
# ==================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


# ==================================
# LOAD DATASET
# ==================================

@st.cache_data
def load_data():

    housing = fetch_california_housing(as_frame=True)

    data = housing.frame

    X = data.drop(columns=["MedHouseVal"])

    y = data["MedHouseVal"]

    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_train, y


try:

    X_train, all_prices = load_data()

except Exception as e:

    st.error(f"Dataset loading failed: {e}")

    st.stop()


try:

    model = load_model()

except FileNotFoundError:

    st.error(
        "Model file not found. Keep price_model.joblib "
        "in the same folder as app.py."
    )

    st.stop()

except Exception as e:

    st.error(f"Model loading failed: {e}")

    st.stop()


# CHECK MODEL FEATURES

model_features = list(
    getattr(model, "feature_names_in_", FEATURES)
)

if model_features != FEATURES:

    st.error("Model feature order does not match.")

    st.stop()


# ==================================
# FEATURE DEFAULTS
# ==================================

defaults = X_train[FEATURES].median().to_dict()


# ==================================
# HOUSE INPUT FUNCTION
# 4 FEATURES IN EACH COLUMN
# ==================================

def house_inputs(name, prefix):

    st.subheader(f"🏠 {name}")

    col1, col2 = st.columns(2)

    with col1:

        med_inc = st.slider(
            "Median income (in $10,000s)",
            float(X_train.MedInc.min()),
            float(X_train.MedInc.max()),
            float(defaults["MedInc"]),
            key=f"{prefix}_income"
        )

        house_age = st.slider(
            "House age (years)",
            float(X_train.HouseAge.min()),
            float(X_train.HouseAge.max()),
            float(defaults["HouseAge"]),
            key=f"{prefix}_age"
        )

        ave_rooms = st.slider(
            "Average rooms per household",
            float(X_train.AveRooms.min()),
            float(X_train.AveRooms.max()),
            float(defaults["AveRooms"]),
            key=f"{prefix}_rooms"
        )

        ave_bedrms = st.slider(
            "Average bedrooms per household",
            float(X_train.AveBedrms.min()),
            float(X_train.AveBedrms.max()),
            float(defaults["AveBedrms"]),
            key=f"{prefix}_bedrooms"
        )

    with col2:

        population = st.slider(
            "Block group population",
            float(X_train.Population.min()),
            float(X_train.Population.max()),
            float(defaults["Population"]),
            key=f"{prefix}_population"
        )

        ave_occup = st.slider(
            "Average household occupancy",
            float(X_train.AveOccup.min()),
            float(X_train.AveOccup.max()),
            float(defaults["AveOccup"]),
            key=f"{prefix}_occupancy"
        )

        latitude = st.slider(
            "Latitude",
            float(X_train.Latitude.min()),
            float(X_train.Latitude.max()),
            float(defaults["Latitude"]),
            key=f"{prefix}_latitude"
        )

        longitude = st.slider(
            "Longitude",
            float(X_train.Longitude.min()),
            float(X_train.Longitude.max()),
            float(defaults["Longitude"]),
            key=f"{prefix}_longitude"
        )

    values = [
        med_inc,
        house_age,
        ave_rooms,
        ave_bedrms,
        population,
        ave_occup,
        latitude,
        longitude
    ]

    input_df = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    return input_df, ave_rooms, ave_bedrms


# ==================================
# PRICE DISTRIBUTION CHART
# ==================================

def show_chart(predictions):

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.hist(
        all_prices,
        bins=50,
        edgecolor="black",
        alpha=0.7
    )

    for name, value in predictions:

        ax.axvline(
            value,
            linestyle="--",
            linewidth=2,
            label=name
        )

    ax.set_title("California House Value Distribution")

    ax.set_xlabel("Median house value (in $100,000)")

    ax.set_ylabel("Number of districts")

    ax.legend()

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ==================================
# SINGLE HOUSE PREDICTION
# ==================================

if mode == "Single House Prediction":

    st.divider()

    st.header("🏠 House Price Estimator")

    st.write(
        "Enter the house and district details "
        "to estimate its median value."
    )

    input_df, rooms, bedrooms = house_inputs(
        "Your Property",
        "single"
    )

    if bedrooms > rooms:

        st.warning(
            "Average bedrooms cannot exceed average rooms."
        )

    else:

        try:

            prediction = float(
                model.predict(input_df)[0]
            )

            price = prediction * 100000

            st.divider()

            # RESULTS LEFT, HISTOGRAM RIGHT

            col1, col2 = st.columns([1, 1.5])

            with col1:

                st.subheader("Prediction Result")

                st.metric(
                    "Estimated Median House Value",
                    f"${price:,.0f}"
                )

                st.caption(
                    f"Model output: {prediction:.4f} "
                    "(in units of $100,000)"
                )

            with col2:

                st.subheader("📊 Price Distribution")

                show_chart([
                    ("Your Property", prediction)
                ])

            with st.expander("View Model Input Details"):

                st.dataframe(
                    input_df,
                    use_container_width=True
                )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# ==================================
# COMPARE TWO HOUSES
# ==================================

elif mode == "Compare Two Houses":

    st.divider()

    st.header("🏡 Compare Two Houses")

    st.write(
        "Adjust the features of both houses "
        "to compare their estimated values."
    )

    col1, col2 = st.columns(2)

    with col1:

        house_a, rooms_a, bedrooms_a = house_inputs(
            "House A",
            "house_a"
        )

    with col2:

        house_b, rooms_b, bedrooms_b = house_inputs(
            "House B",
            "house_b"
        )

    valid_a = bedrooms_a <= rooms_a

    valid_b = bedrooms_b <= rooms_b

    if not valid_a:

        st.warning(
            "House A: Bedrooms cannot exceed average rooms."
        )

    if not valid_b:

        st.warning(
            "House B: Bedrooms cannot exceed average rooms."
        )

    if valid_a and valid_b:

        try:

            prediction_a = float(
                model.predict(house_a)[0]
            )

            prediction_b = float(
                model.predict(house_b)[0]
            )

            price_a = prediction_a * 100000

            price_b = prediction_b * 100000

            difference = abs(price_a - price_b)

            st.divider()

            # RESULTS LEFT, HISTOGRAM RIGHT

            col1, col2 = st.columns([1, 1.5])

            with col1:

                st.subheader("Comparison Results")

                st.metric(
                    "🏠 House A",
                    f"${price_a:,.0f}"
                )

                st.metric(
                    "🏡 House B",
                    f"${price_b:,.0f}"
                )

                st.metric(
                    "Price Difference",
                    f"${difference:,.0f}"
                )

                if price_a > price_b:

                    st.success(
                        "House A has the higher estimated price!"
                    )

                elif price_b > price_a:

                    st.success(
                        "House B has the higher estimated price!"
                    )

                else:

                    st.info(
                        "Both houses have the same estimated price!"
                    )

            with col2:

                st.subheader("📊 Price Distribution Comparison")

                show_chart([
                    ("House A", prediction_a),
                    ("House B", prediction_b)
                ])

            with st.expander("View House Input Details"):

                st.write("House A")

                st.dataframe(house_a)

                st.write("House B")

                st.dataframe(house_b)

        except Exception as e:

            st.error(f"Comparison failed: {e}")


# ==================================
# FOOTER
# ==================================

st.divider()

st.caption(
    "PriceWise | Week 3 Internship Project | "
    "Random Forest House Price Prediction"
)
