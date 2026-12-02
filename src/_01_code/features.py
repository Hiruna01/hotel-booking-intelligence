# src/_01_code/features.py
"""Feature engineering and preprocessing shared by the notebooks and the Streamlit app.

Notebooks 02-04 import only `build_preprocessor`; its behaviour is unchanged.
The app uses `clean_booking` and `add_features` so a new booking is prepared
exactly like the training rows in 01_eda_cleaning.ipynb.
"""
import pandas as pd

SEASON_MAP = {
    "December": "winter", "January": "winter", "February": "winter",
    "March": "spring", "April": "spring", "May": "spring",
    "June": "summer", "July": "summer", "August": "summer",
    "September": "autumn", "October": "autumn", "November": "autumn",
}


def clean_booking(df):
    """Apply the same missing-value fixes as notebook 01 (cell 'missing-value fixes').

    Returns a new DataFrame; the input is not modified.
    """
    df = df.copy()
    if "children" in df:
        df["children"] = df["children"].fillna(0).astype(int)
    if "country" in df:
        df["country"] = df["country"].fillna("Unknown")
    if "agent" in df:
        # Training stored agent as a string: 9.0 -> "9", missing -> "Unknown"
        df["agent"] = df["agent"].apply(
            lambda x: "Unknown" if pd.isna(x) or x == "Unknown" else str(int(float(x)))
        )
    if "meal" in df:
        df["meal"] = df["meal"].replace("Undefined", "SC")
    return df


def add_features(df):
    """Add total_nights, total_guests, is_family, weekend_ratio, season, has_prev_cancel.

    Returns a new DataFrame; the input is not modified.

    Training removed bookings with 0 nights or 0 guests (notebook 01), so the
    models never saw them. They are rejected here instead of producing NaN.

    has_prev_cancel is only used by the segment model. The price and cancel
    models ignore it as long as the caller selects their own columns, e.g.
    X[model.feature_names_in_].
    """
    df = df.copy()
    df["total_nights"] = df["stays_in_week_nights"] + df["stays_in_weekend_nights"]
    df["total_guests"] = df["adults"] + df["babies"] + df["children"]

    if (df["total_nights"] <= 0).any():
        raise ValueError("A booking must have at least 1 night (training excluded 0-night stays).")
    if (df["total_guests"] <= 0).any():
        raise ValueError("A booking must have at least 1 guest (training excluded 0-guest bookings).")

    df["is_family"] = ((df["children"] > 0) | (df["babies"] > 0)).astype(int)
    df["weekend_ratio"] = df["stays_in_weekend_nights"] / df["total_nights"]
    df["season"] = df["arrival_date_month"].map(SEASON_MAP)
    df["has_prev_cancel"] = (df["previous_cancellations"] > 0).astype(int)
    return df


def build_preprocessor(num_cols, cat_cols, poly_degree=None):
    """Shared preprocessing: impute + scale numbers, impute + one-hot categories.

    poly_degree adds polynomial terms on the numeric columns (used in 02_regression).
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures

    num_steps = [
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ]
    if poly_degree:
        num_steps += [
            ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
            ("sc2", StandardScaler()),
        ]
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                             min_frequency=100, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])