"""Hotel Booking Intelligence: Streamlit app.

One booking form in the sidebar feeds three saved models:
  1. price_model.pkl   -> predicted ADR (average daily rate, EUR)
  2. cancel_model.pkl  -> cancellation probability + SHAP explanation
  3. segment_model.pkl -> guest segment (KMeans) + anomaly check (IsolationForest)

All feature engineering lives in src/_01_code/features.py, so a new booking is
prepared exactly like the training rows. The app only collects raw inputs and
hands each model its own columns.

Run locally:  uv run streamlit run app/streamlit_app.py
"""
import datetime as dt
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend: there is no display on a server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

# ---------- Paths (relative to this file, so they work locally and on Streamlit Cloud) ----------
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src._01_code.features import add_features, clean_booking  # noqa: E402

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "clean"
GITHUB_URL = "https://github.com/Hiruna01/hotel-booking-intelligence"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

CAT_FIELDS = ["hotel", "meal", "country", "market_segment", "distribution_channel",
              "reserved_room_type", "assigned_room_type", "deposit_type",
              "customer_type", "agent"]
NUM_FIELDS = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
              "adults", "children", "babies", "previous_cancellations",
              "previous_bookings_not_canceled", "booking_changes",
              "days_in_waiting_list", "required_car_parking_spaces",
              "total_of_special_requests"]

SAME_AS_RESERVED = "Same as reserved"

st.set_page_config(page_title="Hotel Booking Intelligence", page_icon="🏨", layout="wide")


# ---------- Loading (cached: runs once per server, not on every widget change) ----------
@st.cache_resource
def load_models():
    price_model = joblib.load(MODELS_DIR / "price_model.pkl")
    cancel_bundle = joblib.load(MODELS_DIR / "cancel_model.pkl")
    segment_bundle = joblib.load(MODELS_DIR / "segment_model.pkl")
    return price_model, cancel_bundle, segment_bundle


@st.cache_data
def load_form_options():
    """Dropdown choices and defaults (mode / median) from the cleaned training data."""
    df = pd.read_csv(DATA_DIR / "hotel_clean.csv", dtype={"agent": str})

    cats = {}
    for col in CAT_FIELDS:
        counts = df[col].value_counts()
        if col == "agent":  # "Unknown" first, then agent ids in numeric order
            choices = sorted(counts.index, key=lambda a: (a != "Unknown", int(a) if a.isdigit() else 0))
        else:
            choices = sorted(counts.index)
        cats[col] = {"choices": list(choices), "default": counts.index[0]}

    nums = {col: {"median": int(df[col].median()), "max": int(df[col].max())} for col in NUM_FIELDS}

    month_num = df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    dates = pd.to_datetime(pd.DataFrame({"year": df["arrival_date_year"], "month": month_num,
                                         "day": df["arrival_date_day_of_month"]}))
    date_range = {"min": dates.min().date(), "max": dates.max().date(),
                  "median": dates.median().date()}
    return {"cats": cats, "nums": nums, "dates": date_range}


@st.cache_data
def load_segment_profiles():
    return pd.read_csv(DATA_DIR / "segment_profiles.csv")


@st.cache_resource
def get_tree_explainer(_model):
    # Leading underscore tells Streamlit not to try hashing the model object.
    import shap
    return shap.TreeExplainer(_model)


# ---------- Small helpers (input plumbing and display only, no feature logic) ----------
def dataset_week_number(day: dt.date) -> int:
    """Week number as the hotel dataset counts it: weeks start on Sunday and
    week 1 is the week containing 1 January. (Not ISO weeks: ISO matched only
    45% of training rows; this rule matches all 793 arrival dates.)"""
    jan1_offset = (dt.date(day.year, 1, 1).weekday() + 1) % 7  # Sunday = 0
    return (day.timetuple().tm_yday - 1 + jan1_offset) // 7 + 1


def booking_form(opts) -> dict:
    """Sidebar form. Returns one raw booking with the dataset's column names."""
    sb = st.sidebar
    cats, nums, dates = opts["cats"], opts["nums"], opts["dates"]

    def pick(label, col, help=None):
        o = cats[col]
        return sb.selectbox(label, o["choices"], index=o["choices"].index(o["default"]), help=help)

    def count(label, col, min_value=0, help=None):
        n = nums[col]
        return int(sb.number_input(label, min_value=min_value, max_value=max(n["max"], min_value),
                                   value=max(n["median"], min_value), step=1, help=help))

    sb.header("Booking details")
    sb.caption("One booking, scored by all three tabs. Defaults are the most common values in the training data.")

    sb.subheader("Stay")
    hotel = pick("Hotel", "hotel")
    arrival = sb.date_input("Arrival date", value=dates["median"], min_value=dates["min"],
                            max_value=dates["max"],
                            help="Limited to the training period (Jul 2015 – Aug 2017).")
    lead_time = count("Lead time (days booked in advance)", "lead_time")
    weekend_nights = count("Weekend nights", "stays_in_weekend_nights")
    week_nights = count("Week nights", "stays_in_week_nights")

    sb.subheader("Guests")
    adults = count("Adults", "adults", min_value=1)
    children = count("Children", "children")
    babies = count("Babies", "babies")
    meal = pick("Meal plan", "meal", help="BB = bed & breakfast, HB = half board, FB = full board, SC = no meal")
    country = pick("Country", "country")
    is_repeated_guest = int(sb.checkbox("Repeat guest"))
    prev_cancel = count("Previous cancellations", "previous_cancellations")
    prev_not_cancel = count("Previous stays (not cancelled)", "previous_bookings_not_canceled")

    sb.subheader("Booking channel")
    market_segment = pick("Market segment", "market_segment")
    distribution_channel = pick("Distribution channel", "distribution_channel")
    agent = pick("Agent ID", "agent")
    customer_type = pick("Customer type", "customer_type")
    deposit_type = pick("Deposit type", "deposit_type")

    sb.subheader("Room & extras")
    reserved_room = pick("Reserved room type", "reserved_room_type")
    parking = count("Car parking spaces", "required_car_parking_spaces")
    special_requests = count("Special requests", "total_of_special_requests")
    waiting_days = count("Days on waiting list", "days_in_waiting_list")

    with sb.expander("Advanced (price model only)"):
        st.caption("Only known after booking. The price model was trained with them; "
                   "the cancellation model drops them as leaky.")
        assigned_choice = st.selectbox("Assigned room type",
                                       [SAME_AS_RESERVED] + cats["assigned_room_type"]["choices"])
        booking_changes = int(st.number_input("Booking changes", min_value=0,
                                              max_value=nums["booking_changes"]["max"],
                                              value=nums["booking_changes"]["median"], step=1))

    return {
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_year": arrival.year,
        "arrival_date_month": MONTHS[arrival.month - 1],
        "arrival_date_week_number": dataset_week_number(arrival),
        "arrival_date_day_of_month": arrival.day,
        "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": week_nights,
        "adults": adults,
        "children": children,
        "babies": babies,
        "meal": meal,
        "country": country,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": is_repeated_guest,
        "previous_cancellations": prev_cancel,
        "previous_bookings_not_canceled": prev_not_cancel,
        "reserved_room_type": reserved_room,
        "assigned_room_type": reserved_room if assigned_choice == SAME_AS_RESERVED else assigned_choice,
        "booking_changes": booking_changes,
        "deposit_type": deposit_type,
        "agent": agent,
        "days_in_waiting_list": waiting_days,
        "customer_type": customer_type,
        "required_car_parking_spaces": parking,
        "total_of_special_requests": special_requests,
    }


def risk_advice(p: float, threshold: float, deposit_type: str) -> tuple[str, str]:
    """(band, suggested action) for a cancellation probability."""
    if p < threshold:
        return "Low", ("Send the standard confirmation. Count this room as occupied: "
                       "don't overbook against this guest.")
    if p < 0.6:
        return "Medium", ("Send a reminder about 7 days before arrival and ask the guest to "
                          "reconfirm. Offer an easy way to modify instead of cancel.")
    if deposit_type == "No Deposit":
        return "High", ("Require a deposit (or offer a non-refundable rate) to secure this booking. "
                        "Until then, this room is a candidate to overbook against.")
    return "High", ("A deposit is already secured, so revenue is protected. Safe to overbook "
                    "against this room: it is likely to free up.")


def readable_source_columns(prep) -> list[str]:
    """For each column the ColumnTransformer outputs, the raw input column it came from.
    e.g. 'cat__deposit_type_Non Refund' -> 'deposit_type', 'num__lead_time' -> 'lead_time'."""
    cat_cols = next(cols for name, _, cols in prep.transformers_ if name == "cat")
    sources = []
    for out_name in prep.get_feature_names_out():
        group, _, rest = out_name.partition("__")
        if group == "cat":
            sources.append(max((c for c in cat_cols if rest.startswith(c + "_")), key=len))
        else:
            sources.append(rest)
    return sources


def shap_waterfall(pipeline, X: pd.DataFrame, max_display: int = 12):
    """SHAP waterfall for one booking.

    TreeExplainer runs on the model step, applied to the row *after* the pipeline's
    preprocessing. One-hot columns are summed back into their original column
    (SHAP values are additive, so the total is unchanged) and shown with the raw
    form value, e.g. 'deposit_type = Non Refund' instead of 30 one-hot bars.
    """
    import shap

    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    X_t = prep.transform(X)
    explanation = get_tree_explainer(model)(X_t)

    values, base = explanation.values[0], explanation.base_values[0]
    if values.ndim == 2:  # some SHAP versions return one column per class
        values, base = values[:, 1], base[1]

    per_column = pd.Series(values).groupby(readable_source_columns(prep), sort=False).sum()
    raw = X.iloc[0]
    shown = np.array([round(raw[c], 2) if isinstance(raw[c], float) else raw[c]
                      for c in per_column.index], dtype=object)

    exp = shap.Explanation(values=per_column.to_numpy(), base_values=float(np.ravel(base)[0]),
                           data=shown, feature_names=list(per_column.index))
    fig = plt.figure()
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 6)
    return fig


# ---------- Page ----------
st.title("🏨 Hotel Booking Intelligence")
st.caption("Fill in a booking in the sidebar to get a price, a cancellation risk and a guest profile.")

with st.expander("About this project"):
    st.markdown(
        f"""
Three models trained on ~119k bookings from two Portuguese hotels (2015–2017):
a gradient-boosted **price model** for the nightly rate, a cost-tuned **cancellation
classifier**, and **KMeans + Isolation Forest** to profile guests and flag unusual bookings.
Code and notebooks: [GitHub repo]({GITHUB_URL}).

**Limitations**
- `arrival_date_year` acts as a time proxy: the models learned 2015–2017 price levels and
  trends, so the date picker is limited to that period.
- Train/test splits were random, not time-based, so test scores are likely a bit optimistic
  for truly future bookings.
"""
    )

price_model, cancel_bundle, segment_bundle = load_models()
for name, bundle in [("cancel", cancel_bundle), ("segment", segment_bundle)]:
    if bundle["sklearn_version"] != sklearn.__version__:
        st.warning(f"The {name} model was saved with scikit-learn {bundle['sklearn_version']}, "
                   f"but {sklearn.__version__} is installed. Predictions may be wrong.")

opts = load_form_options()
raw_row = pd.DataFrame([booking_form(opts)])

try:
    row = add_features(clean_booking(raw_row))
except ValueError as err:
    st.error(f"This booking can't be scored: {err}\n\nAdjust the nights or guests in the sidebar.")
    st.stop()

# Each model gets ONLY the columns it was trained on.
predicted_adr = float(price_model.predict(row[list(price_model.feature_names_in_)])[0])

X_cancel = row[cancel_bundle["features"]]
cancel_prob = float(cancel_bundle["pipeline"].predict_proba(X_cancel)[0, 1])
threshold = float(cancel_bundle["threshold"])

# A new booking has no real price yet, so the segment model gets the PREDICTED ADR.
X_segment = row.assign(adr=predicted_adr)[segment_bundle["feature_columns"]]
Z = segment_bundle["preprocessor"].transform(X_segment)
cluster = int(segment_bundle["kmeans"].predict(Z)[0])
anomaly = int(segment_bundle["iso"].predict(Z)[0])
anomaly_score = float(segment_bundle["iso"].decision_function(Z)[0])

tab_price, tab_cancel, tab_guest = st.tabs(["💶 Price Advisor", "⚠️ Cancellation Risk", "👥 Guest Insights"])

# ---------- Tab 1: price ----------
with tab_price:
    nights = int(row["total_nights"].iloc[0])
    c1, c2 = st.columns(2)
    c1.metric("Predicted ADR (per night)", f"€{predicted_adr:,.2f}")
    c2.metric(f"Estimated stay revenue ({nights} night{'s' if nights != 1 else ''})",
              f"€{predicted_adr * nights:,.2f}")
    st.caption("Typical error ±€9 (test MAE 9.04, R² 0.92). ADR is the average daily rate for the room.")

# ---------- Tab 2: cancellation ----------
with tab_cancel:
    is_high = cancel_prob >= threshold
    band, action = risk_advice(cancel_prob, threshold, row["deposit_type"].iloc[0])
    c1, c2, c3 = st.columns(3)
    shown_prob = "<1%" if cancel_prob < 0.01 else ">99%" if cancel_prob > 0.99 else f"{cancel_prob:.0%}"
    c1.metric("Cancellation probability", shown_prob)
    c2.metric("Flag", "HIGH" if is_high else "LOW")
    c3.metric("Risk band", band)
    st.caption(f"HIGH means probability ≥ {threshold:.2f}. That threshold was tuned in notebook 04 "
               f"so a missed cancellation costs {cancel_bundle['cost_ratio']}× a false alarm; it is not 0.5.")
    (st.warning if is_high else st.success)(f"**Suggested action:** {action}")

    st.subheader("Why this prediction?")
    try:
        fig = shap_waterfall(cancel_bundle["pipeline"], X_cancel)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Each bar shows how much one input pushes this booking's score (in log-odds) "
                   "away from the average booking E[f(x)]. Red bars push toward cancelling, "
                   "blue toward showing up. One-hot columns are combined back into their original field.")
    except Exception as err:  # explanation is a nice-to-have: never crash the page over it
        st.warning(f"The SHAP explanation couldn't be drawn for this booking ({type(err).__name__}: {err}).")

# ---------- Tab 3: guest insights ----------
with tab_guest:
    profiles = load_segment_profiles()
    profile = profiles.set_index("cluster").loc[cluster]

    c1, c2 = st.columns(2)
    c1.metric("Guest segment", segment_bundle["cluster_names"][cluster])
    c2.metric("Isolation Forest", "Unusual (-1)" if anomaly == -1 else "Normal (1)")

    st.info(f"Segment inputs use the **predicted** ADR (€{predicted_adr:,.2f}) from the price model, "
            "because a new booking has no actual price yet.")
    st.markdown(
        f"**About this segment:** {profile['share']:.0%} of past bookings. These guests typically book "
        f"{profile['lead_time_median']:.0f} days ahead and stay {profile['nights']:.1f} nights with "
        f"{profile['guests']:.1f} guests, paying about €{profile['adr']:.0f} per night. "
        f"{profile['cancel_rate']:.0%} of them cancelled."
    )
    st.caption(f"Anomaly score {anomaly_score:+.3f}: below 0 means unusual. The Isolation Forest "
               "was set to flag the most unusual 1% of training bookings.")

    st.subheader("All segments")
    highlight = "background-color: rgba(255, 193, 7, 0.35)"
    styled = (
        profiles.style
        .apply(lambda r: [highlight if r["cluster"] == cluster else ""] * len(r), axis=1)
        .format({"share": "{:.0%}", "lead_time_median": "{:.0f}", "nights": "{:.1f}",
                 "guests": "{:.1f}", "adr": "€{:.0f}", "special_requests": "{:.2f}",
                 "weekend_ratio": "{:.0%}", "family": "{:.0%}", "repeat_guest": "{:.1%}",
                 "city_hotel": "{:.0%}", "cancel_rate": "{:.0%}"})
    )
    st.dataframe(styled, hide_index=True, width="stretch")
    st.caption("This guest's segment is highlighted. Medians/means per segment from notebook 05.")
