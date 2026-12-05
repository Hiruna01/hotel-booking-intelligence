"""Hotel Booking Intelligence: Streamlit app.

One booking form in the sidebar feeds three saved models:
  1. price_model.pkl   -> predicted ADR (average daily rate, EUR) + SHAP + comparable bookings
  2. cancel_model.pkl  -> cancellation probability, decision math, what-if levers, SHAP
  3. segment_model.pkl -> guest segment (KMeans) + anomaly check (IsolationForest)

All feature engineering lives in src/_01_code/features.py, so a new booking is
prepared exactly like the training rows. The app only collects raw inputs and
hands each model its own columns. What-if scenarios change the RAW inputs and
go through the same clean_booking -> add_features path.

Run locally:  uv run streamlit run app/streamlit_app.py
"""
import datetime as dt
import faulthandler
import sys
import threading
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend: there is no display on a server
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from matplotlib.figure import Figure

# ---------- Paths (relative to this file, so they work locally and on Streamlit Cloud) ----------
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src._01_code.features import add_features, clean_booking  # noqa: E402

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "clean"
GITHUB_URL = "https://github.com/Hiruna01/hotel-booking-intelligence"

PRICE_MAE, PRICE_R2 = 9.20, 0.92      # test-set scores from notebook 02 (Section 9)
CANCEL_PRECISION, CANCEL_RECALL = 0.66, 0.78  # test set at the saved threshold, notebook 04 (Section 8)
SEGMENT_CLEAR_MARGIN = 0.20           # closest centre must be >=20% nearer than the runner-up
RARE_SHARE = 0.05                     # an input shared by <5% of bookings counts as rare
MIN_COMPARABLES = 30                  # fewer than this -> widen the comparison group

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Only fields known when the booking is made. Parking, assigned room type and booking
# changes are filled in later, so no model uses them (notebooks 02 Section 9, 04 Section 8).
CAT_FIELDS = ["hotel", "meal", "country", "market_segment", "distribution_channel",
              "reserved_room_type", "deposit_type", "customer_type", "agent"]
NUM_FIELDS = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
              "adults", "children", "babies", "previous_cancellations",
              "previous_bookings_not_canceled", "days_in_waiting_list",
              "total_of_special_requests"]

st.set_page_config(page_title="Hotel Booking Intelligence", page_icon="🏨", layout="wide")

# If native code ever crashes the process, print the Python stack of every thread to the
# server log first (Streamlit Cloud only shows "Aborted" or "Segmentation fault" otherwise).
if not faulthandler.is_enabled():
    faulthandler.enable(all_threads=True)


@st.cache_resource
def plot_lock() -> threading.Lock:
    """One lock shared by every session on the server, so only one chart is rendered at a time.

    Streamlit runs each visitor's script in its own thread. Charts are built as standalone
    `Figure` objects (never through pyplot, whose global "current figure" is shared by all
    threads and is wiped by Streamlit with plt.close("all") after every run). The lock is
    an extra guard around the native Agg renderer, which is not designed for parallel use."""
    return threading.Lock()


def show_figure(make_figure) -> None:
    """Build a figure with `make_figure()` and send it to the page, holding the lock."""
    with plot_lock():
        st.pyplot(make_figure())


# ---------- Loading (cached: runs once per server, not on every widget change) ----------
@st.cache_resource
def load_models():
    price_model = joblib.load(MODELS_DIR / "price_model.pkl")
    cancel_bundle = joblib.load(MODELS_DIR / "cancel_model.pkl")
    segment_bundle = joblib.load(MODELS_DIR / "segment_model.pkl")
    return price_model, cancel_bundle, segment_bundle


@st.cache_resource
def load_training_data() -> pd.DataFrame:
    """Cleaned training bookings, prepared with the same features.py functions as a new
    booking. cache_resource shares ONE copy across all users (no copy per rerun), so
    callers must treat it as read-only."""
    df = pd.read_csv(DATA_DIR / "hotel_clean.csv", dtype={"agent": str})
    return add_features(clean_booking(df))


@st.cache_data
def load_form_options():
    """Dropdown choices and defaults (mode / median) from the cleaned training data."""
    df = load_training_data()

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
def get_tree_explainer(model_name: str, _model):
    # Streamlit doesn't hash `_model` (leading underscore), so the cache key is the
    # model's NAME. Without it, every model would share the first cached explainer.
    import shap
    return shap.TreeExplainer(_model)


# ---------- Small helpers (input plumbing and display only, no feature logic) ----------
def dataset_week_number(day: dt.date) -> int:
    """Week number as the hotel dataset counts it: weeks start on Sunday and
    week 1 is the week containing 1 January. (Not ISO weeks: ISO matched only
    45% of training rows; this rule matches all 793 arrival dates.)"""
    jan1_offset = (dt.date(day.year, 1, 1).weekday() + 1) % 7  # Sunday = 0
    return (day.timetuple().tm_yday - 1 + jan1_offset) // 7 + 1


def pct(x: float) -> str:
    """Percentage that never shows a misleading 0% or 100%."""
    return "<1%" if x < 0.01 else ">99%" if x > 0.99 else f"{x:.0%}"


def fmt_value(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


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
    special_requests = count("Special requests", "total_of_special_requests")
    waiting_days = count("Days on waiting list", "days_in_waiting_list")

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
        "deposit_type": deposit_type,
        "agent": agent,
        "days_in_waiting_list": waiting_days,
        "customer_type": customer_type,
        "total_of_special_requests": special_requests,
    }


# ---------- Explanations ----------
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


def shap_waterfall(model_name: str, pipeline, X: pd.DataFrame, max_display: int = 12):
    """SHAP waterfall for one booking.

    TreeExplainer runs on the model step, applied to the row *after* the pipeline's
    preprocessing. One-hot columns are summed back into their original column
    (SHAP values are additive, so the total is unchanged) and shown with the raw
    form value, e.g. 'deposit_type = Non Refund' instead of 30 one-hot bars.
    """
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    X_t = prep.transform(X)
    explanation = get_tree_explainer(model_name, model)(X_t)

    values, base = explanation.values[0], explanation.base_values[0]
    if values.ndim == 2:  # some SHAP versions return one column per class
        values, base = values[:, 1], base[1]

    per_column = pd.Series(values).groupby(readable_source_columns(prep), sort=False).sum()
    raw = X.iloc[0]
    shown = np.array([round(raw[c], 2) if isinstance(raw[c], float) else raw[c]
                      for c in per_column.index], dtype=object)

    labels = [f"{v} = {c}" for c, v in zip(per_column.index, shown)]
    return waterfall_figure(per_column.to_numpy(), labels, float(np.ravel(base)[0]), max_display)


def waterfall_figure(values: np.ndarray, labels: list[str], base: float, max_display: int = 12) -> Figure:
    """Draw a SHAP-style waterfall: start at the average prediction E[f(X)], then add each
    column's push (red = up, blue = down) until reaching this booking's prediction f(x).

    Drawn with plain matplotlib on its own Figure instead of shap.plots.waterfall, because
    that function only works through pyplot's shared global state, which is not safe when
    several visitors use the app at the same time."""
    order = np.argsort(-np.abs(values))
    rows = [(labels[i], values[i]) for i in order[: max_display - 1]]
    if len(order) > max_display - 1:  # fold the smallest ones into one row, like SHAP does
        rest = order[max_display - 1:]
        rows.append((f"{len(rest)} other features", values[rest].sum()))
    rows = rows[::-1]  # biggest at the top; the chart is read bottom (E[f(X)]) to top (f(x))

    fig = Figure(figsize=(8, 6))
    ax = fig.add_subplot()
    start = base
    for y, (label, v) in enumerate(rows):
        color = "#ff0051" if v > 0 else "#008bfb"
        ax.barh(y, v, left=start, color=color, height=0.6)
        ax.text(start + v, y, f" {v:+.2f} ", va="center", ha="left" if v > 0 else "right",
                color=color, fontsize=9)
        start += v
    prediction = start

    ax.set_yticks(range(len(rows)), [label for label, _ in rows], fontsize=9)
    ax.axvline(base, color="#999999", lw=0.8, ls="--")
    ax.axvline(prediction, color="#333333", lw=0.8, ls="--")
    path = np.cumsum([base] + [v for _, v in rows])  # every bar edge, base ... prediction
    low, high = path.min(), path.max()
    pad = (high - low) * 0.18 or 1
    ax.set_xlim(low - pad, high + pad)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(f"E[f(X)] = {base:.3f}   →   f(x) = {prediction:.3f}")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    return fig


def comparable_adrs(train: pd.DataFrame, booking: pd.Series) -> tuple[np.ndarray, str]:
    """Actual ADRs of past bookings like this one: same hotel, month and room type.
    Falls back to any room type when there are too few to compare against.
    Only paid bookings (adr > 0), matching the rows the price model was trained on
    in notebook 02 (free/complimentary stays were excluded there)."""
    same = ((train["adr"] > 0)
            & (train["hotel"] == booking["hotel"])
            & (train["arrival_date_month"] == booking["arrival_date_month"]))
    same_room = same & (train["reserved_room_type"] == booking["reserved_room_type"])
    where = f"{booking['hotel']}, {booking['arrival_date_month']}"
    if same_room.sum() >= MIN_COMPARABLES:
        return train.loc[same_room, "adr"].to_numpy(), f"{where}, room type {booking['reserved_room_type']}"
    return (train.loc[same, "adr"].to_numpy(),
            f"{where}, any room type (fewer than {MIN_COMPARABLES} past bookings had room "
            f"type {booking['reserved_room_type']})")


def comparable_price_chart(adrs: np.ndarray, predicted: float) -> Figure:
    fig = Figure(figsize=(8, 3.2))
    ax = fig.add_subplot()
    upper = max(np.percentile(adrs, 99.5), predicted + 2 * PRICE_MAE)
    ax.hist(adrs, bins=40, range=(min(adrs.min(), 0), upper), color="#8c9bb0")
    ax.axvspan(predicted - PRICE_MAE, predicted + PRICE_MAE, color="tab:orange", alpha=0.25,
               label=f"typical error ±€{PRICE_MAE:.0f}")
    ax.axvline(predicted, color="tab:orange", lw=2, label=f"this booking: €{predicted:.0f}")
    ax.set_xlabel("Actual ADR of comparable past bookings (€ per night)")
    ax.set_ylabel("Bookings")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def cancel_probability(raw: pd.DataFrame, cancel_bundle) -> float:
    """Score a RAW booking through the same path as the form: clean -> features -> model."""
    row = add_features(clean_booking(raw))
    return float(cancel_bundle["pipeline"].predict_proba(row[cancel_bundle["features"]])[0, 1])


def what_if_scenarios(booking: pd.Series, deposit_choices: list[str], max_requests: int):
    """Changes a hotel can influence, as edits to the raw form values."""
    scenarios = [(f"Deposit type → {dep}", {"deposit_type": dep})
                 for dep in deposit_choices if dep != booking["deposit_type"]]
    if booking["total_of_special_requests"] < max_requests:
        scenarios.append(("Guest makes 1 more special request",
                          {"total_of_special_requests": booking["total_of_special_requests"] + 1}))
    if booking["market_segment"] != "Direct":
        scenarios.append(("Booked direct with the hotel (no agent)",
                          {"market_segment": "Direct", "distribution_channel": "Direct", "agent": "Unknown"}))
    return scenarios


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


def input_rarity(train: pd.DataFrame, booking: pd.Series, num_cols, cat_cols) -> pd.DataFrame:
    """How common each segment-model input is among past bookings.
    Numbers: share of bookings at least this extreme (in the booking's direction).
    Categories / yes-no: share of bookings with the same value."""
    rows = []
    for col in num_cols:
        x, v = booking[col], train[col]
        p_le, p_ge = (v <= x).mean(), (v >= x).mean()
        share, sign = (p_ge, "≥") if p_ge <= p_le else (p_le, "≤")
        rows.append({"Input": col, "This booking": fmt_value(x), "share": share,
                     "How common": f"{pct(share)} of bookings are {sign} {fmt_value(x)}"})
    for col in cat_cols:
        share = (train[col] == booking[col]).mean()
        rows.append({"Input": col, "This booking": fmt_value(booking[col]), "share": share,
                     "How common": f"{pct(share)} of bookings have this value"})
    out = pd.DataFrame(rows).sort_values("share").reset_index(drop=True)
    out["Rare?"] = np.where(out["share"] < RARE_SHARE, "⚠️ rare", "")
    return out


# ---------- Page ----------
st.title("🏨 Hotel Booking Intelligence")
st.caption("Fill in a booking in the sidebar to get a price, a cancellation risk and a guest profile.")

with st.expander("About this project"):
    st.markdown(
        f"""
Three models trained on ~86k cleaned bookings (119k raw, minus duplicates) from two Portuguese hotels (2015–2017):
a gradient-boosted **price model** for the nightly rate, a cost-tuned **cancellation
classifier**, and **KMeans + Isolation Forest** to profile guests and flag unusual bookings.
Code and notebooks: [GitHub repo]({GITHUB_URL}).

**Limitations**
- `arrival_date_year` acts as a time proxy: the models learned 2015–2017 price levels and
  trends, so the date picker is limited to that period.
- Train/test splits were random, not time-based, so test scores are likely a bit optimistic
  for truly future bookings.
- Explanations (SHAP, what-ifs, rarity) describe patterns the models learned from the data,
  not causes.
- `required_car_parking_spaces` leaks the outcome: none of the 7,290 bookings with parking
  was cancelled, so the field is most likely recorded at arrival. The cancellation model was
  retrained without it (test ROC-AUC 0.914 → 0.901, the honest number). The price model was
  also retrained without it and the two other after-booking fields (assigned room type, booking
  changes): test MAE €9.04 → €9.20. So the form only asks for what is known when the booking is made.
"""
    )

price_model, cancel_bundle, segment_bundle = load_models()
for name, bundle in [("cancel", cancel_bundle), ("segment", segment_bundle)]:
    if bundle["sklearn_version"] != sklearn.__version__:
        st.warning(f"The {name} model was saved with scikit-learn {bundle['sklearn_version']}, "
                   f"but {sklearn.__version__} is installed. Predictions may be wrong.")

opts = load_form_options()
train = load_training_data()
raw_row = pd.DataFrame([booking_form(opts)])

try:
    row = add_features(clean_booking(raw_row))
except ValueError as err:
    st.error(f"This booking can't be scored: {err}\n\nAdjust the nights or guests in the sidebar.")
    st.stop()

# Each model gets ONLY the columns it was trained on.
X_price = row[list(price_model.feature_names_in_)]
predicted_adr = float(price_model.predict(X_price)[0])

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
    adrs, compared_with = comparable_adrs(train, row.iloc[0])
    share_below = float((adrs < predicted_adr).mean())

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted ADR (per night)", f"€{predicted_adr:,.2f}")
    c2.metric(f"Estimated stay revenue ({nights} night{'s' if nights != 1 else ''})",
              f"€{predicted_adr * nights:,.2f}")
    c3.metric("Comparable bookings' median ADR", f"€{np.median(adrs):,.2f}")
    st.caption(f"Typical error ±€{PRICE_MAE:.0f} (test MAE {PRICE_MAE}, R² {PRICE_R2}). "
               "ADR is the average daily rate for the room.")

    st.subheader("Is this price reasonable?")
    st.markdown(f"The prediction is higher than **{pct(share_below)}** of {len(adrs):,} past bookings "
                f"for {compared_with}.")
    show_figure(lambda: comparable_price_chart(adrs, predicted_adr))
    st.caption("Paid past bookings (ADR > 0) from all years (2015–2017), cancelled ones included: the "
               "same kind of rows the price model was trained on. A prediction far into either tail "
               "is worth a second look.")

    st.subheader("Why this price?")
    try:
        show_figure(lambda: shap_waterfall("price", price_model, X_price))
        st.caption("Bars are in **€ per night**. The model starts from the average prediction E[f(x)] "
                   "and each input adds or removes euros to reach this booking's price f(x). "
                   "One-hot columns are combined back into their original field.")
    except Exception as err:  # explanation is a nice-to-have: never crash the page over it
        st.warning(f"The SHAP explanation couldn't be drawn ({type(err).__name__}: {err}).")

# ---------- Tab 2: cancellation ----------
with tab_cancel:
    is_high = cancel_prob >= threshold
    band, action = risk_advice(cancel_prob, threshold, row["deposit_type"].iloc[0])
    c1, c2, c3 = st.columns(3)
    c1.metric("Cancellation probability", pct(cancel_prob))
    c2.metric("Flag", "HIGH" if is_high else "LOW")
    c3.metric("Risk band", band)
    st.caption(f"HIGH means probability ≥ {threshold:.2f}, not 0.5. On the test set, "
               f"{CANCEL_PRECISION:.0%} of bookings flagged HIGH really cancelled, and the model "
               f"caught {CANCEL_RECALL:.0%} of all cancellations.")
    (st.warning if is_high else st.success)(f"**Suggested action:** {action}")

    # --- Decision math: why the threshold is where it is ---
    st.subheader("The decision math")
    ratio = cancel_bundle["cost_ratio"]
    cost_act, cost_ignore = 1 - cancel_prob, ratio * cancel_prob
    break_even = 1 / (1 + ratio)
    c1, c2, c3 = st.columns(3)
    c1.metric("Expected cost if we act", f"{cost_act:.2f}")
    c2.metric("Expected cost if we don't", f"{cost_ignore:.2f}")
    c3.metric("Break-even probability", f"{break_even:.2f}")
    cheaper = "acting" if cost_act < cost_ignore else "doing nothing"
    st.markdown(
        f"**1 unit** = the cost of one unneeded action (a reminder or deposit request to a guest who "
        f"would have come anyway). A missed cancellation (an empty room) costs **{ratio} units**.\n\n"
        f"- Act: we waste 1 unit if the guest comes, so the expected cost is 1 − p = **{cost_act:.2f}**.\n"
        f"- Don't act: we lose {ratio} units if they cancel, so the expected cost is {ratio} × p = **{cost_ignore:.2f}**.\n\n"
        f"Acting is cheaper whenever p > 1 / (1 + {ratio}) = **{break_even:.2f}**. For this booking, "
        f"**{cheaper} is cheaper**. The cost sweep on real data (notebook 04, Section 8) found the best threshold at "
        f"{threshold:.2f}, close to this theory, and that is what the app uses."
    )

    # --- What-if levers ---
    st.subheader("What would change the risk?")
    scenarios = what_if_scenarios(raw_row.iloc[0], opts["cats"]["deposit_type"]["choices"],
                                  opts["nums"]["total_of_special_requests"]["max"])
    what_if = pd.DataFrame([
        {"What if…": label, "Probability": 100 * p, "Change": 100 * (p - cancel_prob),
         "Flag": "HIGH" if p >= threshold else "LOW"}
        for label, changes in scenarios
        for p in [cancel_probability(raw_row.assign(**changes), cancel_bundle)]
    ]).sort_values("Change")
    st.dataframe(
        what_if, hide_index=True, width="stretch",
        column_config={
            "Probability": st.column_config.NumberColumn(format="%.0f%%"),
            "Change": st.column_config.NumberColumn("Change (percentage points)", format="%+.0f"),
        },
    )
    st.caption(
        f"Each row rescores this booking (now {pct(cancel_prob)}) with one change. These are patterns "
        "the model learned, **not causes**. For example, in this dataset non-refundable bookings "
        "cancelled far more often, so asking for a non-refundable deposit makes the score go *up*. "
        "Use these to see what drives the score, not as guaranteed effects."
    )

    # --- SHAP ---
    st.subheader("Why this prediction?")
    try:
        show_figure(lambda: shap_waterfall("cancel", cancel_bundle["pipeline"], X_cancel))
        st.caption("Each bar shows how much one input pushes this booking's score (in log-odds) "
                   "away from the average booking E[f(x)]. Red bars push toward cancelling, "
                   "blue toward showing up. One-hot columns are combined back into their original field.")
    except Exception as err:  # explanation is a nice-to-have: never crash the page over it
        st.warning(f"The SHAP explanation couldn't be drawn for this booking ({type(err).__name__}: {err}).")

# ---------- Tab 3: guest insights ----------
with tab_guest:
    profiles = load_segment_profiles()
    profile = profiles.set_index("cluster").loc[cluster]
    names = segment_bundle["cluster_names"]

    distances = segment_bundle["kmeans"].transform(Z)[0]
    order = np.argsort(distances)
    nearest, runner_up = int(order[0]), int(order[1])
    margin = 1 - distances[nearest] / distances[runner_up]
    clear_fit = margin >= SEGMENT_CLEAR_MARGIN

    st.caption("Guest segment")  # a heading, not a metric card: long names get cut off in cards
    st.subheader(names[cluster])
    c2, c3 = st.columns(2)
    c2.metric("Segment fit", "Clear" if clear_fit else "Borderline",
              help=f"Clear when the nearest segment centre is at least {SEGMENT_CLEAR_MARGIN:.0%} "
                   "closer than the runner-up.")
    c3.metric("Isolation Forest", "Unusual (-1)" if anomaly == -1 else "Normal (1)")

    st.info(f"Segment inputs use the **predicted** ADR (€{predicted_adr:,.2f}) from the price model, "
            "because a new booking has no actual price yet.")
    st.markdown(
        f"**About this segment:** {profile['share']:.0%} of past bookings. These guests typically book "
        f"{profile['lead_time_median']:.0f} days ahead and stay {profile['nights']:.1f} nights with "
        f"{profile['guests']:.1f} guests, paying about €{profile['adr']:.0f} per night. "
        f"{profile['cancel_rate']:.0%} of them cancelled."
    )

    # --- Distance to every segment ---
    st.subheader("How close is this guest to each segment?")
    if clear_fit:
        st.markdown(f"A **clear fit**: {names[nearest]} is {margin:.0%} closer than the runner-up, "
                    f"{names[runner_up]}.")
    else:
        st.markdown(f"**Borderline** between **{names[nearest]}** and **{names[runner_up]}** "
                    f"(only {margin:.0%} apart). Small changes to the booking could switch the segment.")
    dist_table = pd.DataFrame({"Segment": [names[i] for i in order],
                               "Distance": distances[order]})
    st.dataframe(
        dist_table, hide_index=True, width="stretch",
        column_config={"Distance": st.column_config.ProgressColumn(
            "Distance to segment centre (smaller = more similar)", format="%.2f",
            min_value=0.0, max_value=float(distances.max()))},
    )
    st.caption("Distances are measured on the model's scaled inputs, the same space KMeans used "
               "to assign the segment.")

    # --- What makes this booking (un)usual ---
    st.subheader("What's unusual about this booking?")
    rarity = input_rarity(train, X_segment.iloc[0],
                          segment_bundle["num_cols"] + segment_bundle["log_cols"],
                          segment_bundle["bin_cols"] + segment_bundle["cat_cols"])
    rare = rarity[rarity["share"] < RARE_SHARE]
    if anomaly == -1 and len(rare):
        st.warning("**Flagged as unusual.** Rarest inputs: " + "; ".join(
            f"{r['Input']} = {r['This booking']} ({r['How common']})" for _, r in rare.head(3).iterrows()))
    elif anomaly == -1:
        st.warning("**Flagged as unusual**, but no single input is rare. It's the *combination* "
                   "of inputs that past bookings rarely had.")
    else:
        st.success(f"**Normal booking** (anomaly score {anomaly_score:+.3f}; below 0 would be unusual).")
    st.dataframe(rarity[["Input", "This booking", "How common", "Rare?"]],
                 hide_index=True, width="stretch")
    st.caption("These are the segment model's inputs, rarest first, compared with all past bookings "
               "(adr is compared with actual past prices). The Isolation Forest flags the most unusual "
               "1% of training bookings and judges inputs *together*, so this single-input table "
               "explains most flags but not all.")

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
