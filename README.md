# 🏨 Hotel Booking Intelligence

**Predict the price, the cancellation risk and the guest type of a hotel booking, and explain every decision.**

An end-to-end machine learning project on 119k real hotel bookings: data cleaning and EDA,
regression, classification, clustering and anomaly detection, served in an interactive
Streamlit app with SHAP explanations and what-if analysis.

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![SHAP](https://img.shields.io/badge/explainability-SHAP-8A2BE2)

**[▶️ Live demo](https://hotel-booking-intelligence-6obx7fqptmsscngjpbz2pm.streamlit.app/)** 

<!-- 📸 SCREENSHOT: app-overview.png
     A full-width shot of the app with the sidebar form open and the Price Advisor tab showing.
     Save it as docs/images/app-overview.png -->

![Hotel Booking Intelligence app](docs/images/app-overview.png)

---

## Contents

- [The problem](#the-problem)
- [What the app does](#what-the-app-does)
- [Results](#results)
- [Key findings](#key-findings)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Run it locally](#run-it-locally)
- [Limitations and next steps](#limitations-and-next-steps)
- [Data source](#data-source)

---

## The problem

Hotels lose money in three ways that data can help with:

1. **Pricing:** a room priced too low leaves money on the table; too high and it stays empty.
2. **Cancellations:** about 1 in 4 bookings in this dataset was cancelled, often too late to resell the room.
3. **Not knowing the guest:** a family on a summer holiday and a last-minute business traveller need different offers and policies.

This project builds one model for each problem and puts all three behind a single booking form,
so a revenue manager can enter a booking and see the price, the risk and the guest profile together,
along with **why** the models decided what they did.

---

## What the app does

Fill in one booking in the sidebar. All three tabs score it.

| Tab                              | Question it answers                                     | Model                                                                    | Explanations shown                                          |
| -------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------------- |
| 💶 **Price Advisor**       | What should this room cost per night?                   | Histogram gradient boosting (regression)                                 | SHAP waterfall in €, comparison with similar past bookings |
| ⚠️ **Cancellation Risk** | Will this guest cancel, and what should we do?          | Histogram gradient boosting (classification) with a cost-tuned threshold | Decision math, what-if levers, SHAP waterfall               |
| 👥 **Guest Insights**      | What type of guest is this, and is the booking unusual? | K-Means (5 segments) + Isolation Forest                                  | Distance to every segment, rarity of each input             |

<!-- 📸 SCREENSHOT: price-advisor.png
     Price Advisor tab: the metric cards, the "Is this price reasonable?" histogram
     and the top of the SHAP waterfall. Save as docs/images/price-advisor.png -->

![Price Advisor tab](docs/images/price-advisor.png)

<!-- 📸 SCREENSHOT: cancellation-risk.png
     Cancellation Risk tab: probability / flag / risk band cards, the suggested action,
     "The decision math" and the "What would change the risk?" table.
     Tip: the default booking (37%, HIGH, Medium band) shows every section well.
     Save as docs/images/cancellation-risk.png -->

![Cancellation Risk tab](docs/images/cancellation-risk.png)

<!-- 📸 SCREENSHOT: guest-insights.png
     Guest Insights tab: segment name, fit and anomaly cards, plus the distance bars.
     Tip: the "long-lead non-refund group" test booking shows an Unusual (-1) flag with reasons.
     Save as docs/images/guest-insights.png -->

![Guest Insights tab](docs/images/guest-insights.png)

### Design choices in the app

- **One feature pipeline for training and serving.** New bookings go through the same
  `clean_booking` → `add_features` functions in [`src/_01_code/features.py`](src/_01_code/features.py)
  that prepared the training data, so the app can't drift from the notebooks.
- **Each model gets only its own columns**, read from the saved model (`feature_names_in_`
  or the bundle's `features` list), never typed by hand.
- **The form only asks for what is known when the booking is made.** Parking, the assigned room
  and booking changes are filled in later, so no model uses them.
- **The segment model needs a price**, but a new booking doesn't have one yet, so it uses
  the price model's prediction and says so in the UI.
- **The cancellation threshold is 0.35, not 0.5.** A missed cancellation costs about 2× a
  false alarm, so flagging is worth it from p ≈ 1/(1+2) ≈ 0.33; the cost sweep on real data
  picked 0.35. The app shows this calculation.
- **Explanations never crash the page.** If SHAP fails, the app shows a warning and keeps the predictions.

---

## Results

All scores are on a held-out test set that was used once, at the very end.

### 💶 Price Advisor: predicting the nightly rate (ADR)

| Model                                                                         | MAE (€)  | R²       |
| ----------------------------------------------------------------------------- | -------- | -------- |
| Mean baseline (CV)                                                            | 38.83    | 0.00     |
| Linear regression (CV)                                                        | 21.27    | 0.67     |
| SVR, RBF kernel (CV, 20k sample)                                              | 12.59    | 0.85     |
| Tuned histogram gradient boosting, all columns (test)                         | 9.04     | 0.92     |
| **Tuned histogram gradient boosting, booking-time columns only: final model (test)** | **9.20** | **0.92** |

A suggested price is typically within about **€9** of the real rate. The error grows with
price: about €7 for mid-range rooms, about €18 above €200 a night. The final model leaves out
three columns that are only known after booking (see [Key findings](#key-findings)); that costs
€0.16 of MAE (R² 0.919 → 0.915).

### ⚠️ Cancellation Risk

| Model (cross-validation, threshold 0.5)                           | ROC-AUC         | F1              |
| ----------------------------------------------------------------- | --------------- | --------------- |
| Majority baseline                                                 | 0.500           | 0.000           |
| Logistic regression                                               | 0.855           | 0.578           |
| Random forest (tuned)                                             | 0.910           | 0.697           |
| Gradient boosting (tuned)                                         | 0.912           | 0.701           |
| **Gradient boosting (tuned), parking removed: final model** | **0.900** | **0.682** |

The rows above the final model were scored while `required_car_parking_spaces` was still a feature.
It later turned out to leak the outcome (see [Key findings](#key-findings)), so those scores are slightly
optimistic. They're kept because they show how the model was chosen.

**On the test set at the cost-optimal threshold (0.35):** ROC-AUC **0.901**,
recall **0.78** (catches 78% of cancellations), precision **0.66**.
With the leaky parking column, the same model had scored 0.914 / 0.83 / 0.65. All of that difference
came from bookings whose outcome the parking field gave away.
The full comparison of all 19 model variants is in [`reports/final_classification_leaderboard.csv`](reports/final_classification_leaderboard.csv).

<!-- 🖼️ IMAGE (optional): cost-sweep.png
     The cost-vs-threshold curve from notebook 04 (section 5.1). The final model's sweep (section 8.2) picks 0.35.
     Save as docs/images/cost-sweep.png -->

![Cost of each threshold at different cost ratios](docs/images/cost-sweep.png)

### 👥 Guest Insights

K-Means with **k = 5** (silhouette 0.163, the best of k = 2–10). Isolation Forest flags the
**1% most unusual** bookings (864) for review.

| Segment                              | Share | Typical booking                             | Cancel rate |
| ------------------------------------ | ----- | ------------------------------------------- | ----------- |
| Early-booked long-stay holidaymakers | 29%   | Books ~115 days ahead, ~5.4 nights          | 34%         |
| High-touch online leisure couples    | 25%   | Most special requests, online travel agents | 25%         |
| Premium families                     | 13%   | Families, highest price (~€189/night)      | 43%         |
| Last-minute business travellers      | 20%   | Books ~4 days ahead, weekday stays          | 14%         |
| Weekend city getaways                | 13%   | Short stays, mostly weekend nights          | 22%         |

<!-- 🖼️ IMAGE (optional): segments-pca.png
     The PCA scatter coloured by segment from notebook 05. Save as docs/images/segments-pca.png -->

![Guest segments on the first two principal components](docs/images/segments-pca.png)

---

## Key findings

1. **Price is driven by hotel type, then by the time of year and booking channel.** Seasonality is
   strong and doesn't follow a straight line across the year, and the effects interact (season ×
   room type), which is why tree models cut the linear model's error by more than half.
2. **Data leakage was the biggest trap.** `reservation_status` gives the answer away, and
   `assigned_room_type` and `booking_changes` are only known after booking. All were removed from
   the cancellation model. A third leak surfaced later through the app's what-if feature: adding a
   parking space dropped any booking's risk to about 0%. None of the 7,290 bookings with parking was
   ever cancelled, in either hotel or any year, so `required_car_parking_spaces` is recorded at check-in.
   Removing it cost 0.013 ROC-AUC, and 0.901 is the honest score ([notebook 04, section 8](notebooks/04_classification_part_2.ipynb)).
   The price model was then retrained without all three after-booking columns too. None of them gives
   away the price, but the app can't know them when it quotes one. MAE went from €9.04 to €9.20
   ([notebook 02, section 9](notebooks/02_regression.ipynb)).
3. **A threshold is a business decision, not a default.** Moving from 0.5 to 0.35 raises recall
   from 0.64 to 0.78 in cross-validation, which is the cheapest trade-off at a 2:1 cost ratio. Model probabilities matched the theoretical
   optimum closely, so they are well calibrated.
4. **Guests form a spectrum, not crisp groups.** Silhouette scores are low (0.14–0.16) and DBSCAN
   found no density gaps. The 5 segments are useful categories for policy, not natural boundaries.
5. **Segments differ in cancellation risk although risk was never a clustering input:**
   from 14% (business travellers) to 43% (premium families).

---

## How it works

```mermaid
flowchart LR
    A[("Raw bookings<br/>119,390 rows")] --> B["01 EDA and cleaning<br/>duplicates, leakage, bad rows"]
    B --> C[("hotel_clean.csv<br/>~86k rows")]
    C --> D["02 Regression<br/>price_model.pkl"]
    C --> E["03-04 Classification<br/>cancel_model.pkl"]
    C --> F["05 Unsupervised<br/>segment_model.pkl"]
    G["features.py<br/>clean_booking + add_features"] -. same code .-> B
    G -. same code .-> H
    D --> H["Streamlit app<br/>(predicted price feeds<br/>the segment model)"]
    E --> H
    F --> H
```

**Engineered features** (in `features.py`): `total_nights`, `total_guests`, `is_family`,
`weekend_ratio`, `season`, `has_prev_cancel`.

---

## Project structure

```
├── app/
│   └── streamlit_app.py          # the Streamlit app (3 tabs + explanations)
├── data/
│   ├── hotel_bookings.csv        # raw Kaggle data
│   └── clean/
│       ├── hotel_clean.csv       # cleaned data used by every notebook and the app
│       ├── segment_profiles.csv  # one row per guest segment
│       └── flagged_bookings.csv  # bookings flagged by Isolation Forest
├── models/
│   ├── price_model.pkl           # sklearn Pipeline (preprocessing + HistGradientBoostingRegressor)
│   ├── cancel_model.pkl          # dict: pipeline, threshold, cost ratio, feature list
│   └── segment_model.pkl         # dict: preprocessor, KMeans, IsolationForest, segment names
├── notebooks/
│   ├── 01_eda_cleaning.ipynb
│   ├── 02_regression.ipynb
│   ├── 03_classification_part_1.ipynb
│   ├── 04_classification_part_2.ipynb
│   └── 05_unsupervised.ipynb
├── reports/                      # model leaderboards (CSV)
├── src/_01_code/features.py      # shared cleaning + feature engineering
├── pyproject.toml / uv.lock      # dependencies (managed with uv)
└── requirements.txt              # exported for Streamlit Community Cloud
```

| Notebook                                                            | What it covers                                                                                |
| ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [01 EDA &amp; cleaning](notebooks/01_eda_cleaning.ipynb)             | Data-quality audit, EDA, leakage removal, duplicates, feature engineering                     |
| [02 Regression](notebooks/02_regression.ipynb)                       | Linear, polynomial, Ridge/Lasso/ElasticNet, KNN, SVR, trees, boosting; tuning; error analysis; after-booking column check, final model |
| [03 Classification part 1](notebooks/03_classification_part_1.ipynb) | Logistic regression, Naive Bayes, KNN, SVM, decision tree, random forest, learning curve      |
| [04 Classification part 2](notebooks/04_classification_part_2.ipynb) | Gradient boosting, MLP, tuning, cost-based threshold, SHAP, parking leak check, final model   |
| [05 Unsupervised](notebooks/05_unsupervised.ipynb)                   | PCA, K-Means, hierarchical, DBSCAN, Isolation Forest, segment profiles                        |

---

## Run it locally

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
git clone https://github.com/Hiruna01/hotel-booking-intelligence.git
cd hotel-booking-intelligence
uv sync
uv run streamlit run app/streamlit_app.py
```

The app opens at http://localhost:8501. To explore the notebooks:

```bash
uv run jupyter lab
```

> **Why scikit-learn is pinned to 1.9.1:** a pickled model only loads reliably with the exact
> scikit-learn version that saved it. The app shows a warning if the versions don't match.

### Deploying to Streamlit Community Cloud

Point a new app at `app/streamlit_app.py` on the `main` branch, and choose **Python 3.14** under
**Advanced settings**. Community Cloud installs dependencies from `uv.lock`.

---

## Limitations and next steps

**Limitations**

- **Year acts as a time proxy.** The models learned 2015–2017 price levels, so the app only accepts
  arrival dates in that period.
- **Random, not time-based, train/test split.** Test scores are likely a bit optimistic for truly future bookings.
- **Price errors grow with price.** Expensive peak-season rooms, the ones with the most revenue at stake, are the hardest to predict.
- **Explanations show patterns, not causes.** For example, non-refundable bookings cancelled *more*
  often in this data, so "require a non-refundable deposit" raises the predicted risk.

**Next steps**

- [X] Retrain the cancellation model without `required_car_parking_spaces` and compare (notebook 04, section 8)
- [X] Retrain the price model without the after-booking columns (notebook 02, section 9)
- [ ] Time-based validation (train on 2015–2016, test on 2017)
- [ ] Gaussian Mixture Model for soft segment membership
- [ ] Calibrate the price model's uncertainty (prediction intervals instead of one MAE for all prices)

---

## Data source

[Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) on Kaggle,
originally published by Nuno Antonio, Ana de Almeida and Luís Nunes:
*"Hotel booking demand datasets"*, Data in Brief 22 (2019).
119,390 bookings from a city hotel and a resort hotel in Portugal, July 2015 – August 2017.

---

## Tech stack

Python · pandas · NumPy · scikit-learn · SHAP · Matplotlib · Seaborn · Streamlit · Jupyter · uv

## Author

**Hiruna** · [GitHub](https://github.com/Hiruna01)

<!-- TODO: add a LICENSE file (MIT is common for portfolio projects) and link it here -->
