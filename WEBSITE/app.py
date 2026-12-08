
from flask import Flask, render_template, jsonify, request
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "cleaned_inventory_data.csv"
MODEL_FILE = BASE_DIR / "demand_model.pkl"
EXPIRY_FILE = BASE_DIR / "expiry_risk_predictions.csv"
WASTE_FILE = BASE_DIR / "waste_predictions.csv"
REORDER_FILE = BASE_DIR / "reorder_recommendations.csv"


# ============================================================
# 2. LOAD MAIN DATASET
# ============================================================

df = pd.read_csv(DATA_FILE)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date"])


# ============================================================
# 3. CONVERT NUMERIC COLUMNS
# ============================================================

numeric_columns = [
    "Inventory Level", "Units Sold",
    "Units Ordered", "Price", "Discount",
    "Promotion", "Competitor Pricing",
    "Epidemic", "Demand"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    ).fillna(0)


# ============================================================
# 4. PREPARE PRODUCT DATA
# ============================================================

df["Product ID"] = df["Product ID"].astype(str)

df = df.sort_values(
    ["Product ID", "Date"]
).reset_index(drop=True)


# ============================================================
# 5. LOAD TRAINED MODEL
# ============================================================

model = joblib.load(MODEL_FILE)


# ============================================================
# 6. LOAD EXPIRY PREDICTIONS
# ============================================================

expiry_df = pd.read_csv(EXPIRY_FILE)

expiry_df["Product ID"] = (
    expiry_df["Product ID"].astype(str).str.strip()
)

expiry_numeric_columns = [
    "Inventory Level",
    "Daily_Demand",
    "Remaining_Shelf_Life",
    "Expected_Sales",
    "Predicted_Waste",
    "Waste_Percentage"
]

for col in expiry_numeric_columns:
    expiry_df[col] = pd.to_numeric(
        expiry_df[col], errors="coerce"
    ).fillna(0)

expiry_df["Expiry_Risk"] = (
    expiry_df["Expiry_Risk"].astype(str).str.strip()
)

print("Expiry Risk dataset loaded successfully!")


# ============================================================
# 7. LOAD WASTE PREDICTIONS
# ============================================================

waste_df = pd.read_csv(WASTE_FILE)

waste_df["Product ID"] = (
    waste_df["Product ID"].astype(str)
)

for col in [
    "Expected_Sales",
    "Predicted_Waste",
    "Waste_Percentage"
]:
    waste_df[col] = pd.to_numeric(
        waste_df[col], errors="coerce"
    ).fillna(0)

waste_df["Expiry_Risk"] = (
    waste_df["Expiry_Risk"].astype(str).str.strip()
)

print("Waste Prediction dataset loaded successfully!")


# ============================================================
# 8. LOAD REORDER RECOMMENDATIONS
# ============================================================

reorder_df = pd.read_csv(REORDER_FILE)

reorder_df["Product ID"] = (
    reorder_df["Product ID"].astype(str).str.strip()
)

reorder_numeric_columns = [
    "Inventory Level",
    "Forecast_Demand",
    "Safety_Stock",
    "Stock_Coverage",
    "Recommended_Order"
]

for col in reorder_numeric_columns:
    reorder_df[col] = pd.to_numeric(
        reorder_df[col], errors="coerce"
    ).fillna(0)

reorder_df["Reorder_Status"] = (
    reorder_df["Reorder_Status"].astype(str).str.strip()
)

print("Reorder Recommendations loaded successfully!")


# ============================================================
# 9. MODEL FEATURE ORDER
# ============================================================

FEATURES = [
    "Day", "Month", "DayOfWeek", "Year",
    "Lag_1", "Lag_7", "Rolling_Mean_7",
    "Inventory Level", "Units Ordered",
    "Price", "Discount", "Promotion",
    "Competitor Pricing", "Epidemic"
]


# ============================================================
# 10. DEMAND FORECASTING FUNCTION
# ============================================================

def forecast_future_demand(product_id, days=7):

    product_df = df[
        df["Product ID"] == str(product_id)
    ].copy()

    product_df = product_df.sort_values("Date")

    if product_df.empty:
        return []

    history = product_df["Demand"].astype(float).tolist()

    latest = product_df.iloc[-1]
    last_date = product_df["Date"].max()

    predictions = []

    for day in range(1, days + 1):

        future_date = last_date + pd.Timedelta(days=day)

        lag_1 = history[-1]

        lag_7 = history[-7] if len(history) >= 7 else history[0]

        recent_values = history[-7:]

        rolling_mean_7 = (
            sum(recent_values) / len(recent_values)
        )

        input_data = pd.DataFrame(
            [{
                "Day": future_date.day,
                "Month": future_date.month,
                "DayOfWeek": future_date.dayofweek,
                "Year": future_date.year,
                "Lag_1": lag_1,
                "Lag_7": lag_7,
                "Rolling_Mean_7": rolling_mean_7,
                "Inventory Level": latest["Inventory Level"],
                "Units Ordered": latest["Units Ordered"],
                "Price": latest["Price"],
                "Discount": latest["Discount"],
                "Promotion": latest["Promotion"],
                "Competitor Pricing": latest["Competitor Pricing"],
                "Epidemic": latest["Epidemic"]
            }],
            columns=FEATURES
        )

        prediction = float(model.predict(input_data)[0])
        prediction = max(0, prediction)

        predictions.append({
            "date": future_date.strftime("%Y-%m-%d"),
            "predicted_demand": round(prediction, 2)
        })

        history.append(prediction)

    return predictions


# ============================================================
# 11. DASHBOARD DATA
# ============================================================

def get_dashboard_data(product_id="P0001"):

    forecast = forecast_future_demand(product_id)

    total_forecast = None

    if forecast:
        total_forecast = round(
            sum(x["predicted_demand"] for x in forecast), 2
        )

    expiry_risk_count = int(
        (expiry_df["Expiry_Risk"] != "Low Risk").sum()
    )

    urgent_count = int(
        (reorder_df["Reorder_Status"] == "Urgent Order").sum()
    )

    required_count = int(
        (reorder_df["Reorder_Status"] == "Order Required").sum()
    )

    reorder_alert_count = urgent_count + required_count

    return {
        "total_products": int(df["Product ID"].nunique()),
        "total_stock": int(df["Inventory Level"].sum()),
        "total_sales": int(df["Units Sold"].sum()),
        "total_forecast": total_forecast,
        "forecast": forecast,
        "selected_product": product_id,
        "product_ids": sorted(df["Product ID"].unique().tolist()),
        "expiry_risk_count": expiry_risk_count,
        "reorder_alert_count": reorder_alert_count
    }


# ============================================================
# 12. MAIN DASHBOARD
# ============================================================

@app.route("/")
def home():

    product_id = request.args.get("product", "P0001")

    data = get_dashboard_data(product_id)

    return render_template("index.html", **data)


# ============================================================
# 13. DEMAND FORECAST PAGE
# ============================================================

@app.route("/forecast")
def forecast_page():

    product_id = request.args.get("product", "P0001")

    data = get_dashboard_data(product_id)

    return render_template("forecast.html", **data)


# ============================================================
# 14. EXPIRY RISK PAGE WITH PRODUCT SELECTION
# ============================================================

@app.route("/expiry")
def expiry_page():

    product_id = request.args.get("product", "").strip()

    product_ids = sorted(
        expiry_df["Product ID"].unique().tolist()
    )

    if product_id in product_ids:

        selected_df = expiry_df[
            expiry_df["Product ID"] == product_id
        ]

    else:
        product_id = ""
        selected_df = expiry_df.iloc[0:0]

    expiry_data = selected_df.to_dict(orient="records")

    high_risk = int(
        (selected_df["Expiry_Risk"] == "High Risk").sum()
    )

    medium_risk = int(
        (selected_df["Expiry_Risk"] == "Medium Risk").sum()
    )

    low_risk = int(
        (selected_df["Expiry_Risk"] == "Low Risk").sum()
    )

    return render_template(
        "expiry.html",
        expiry_data=expiry_data,
        high_risk=high_risk,
        medium_risk=medium_risk,
        low_risk=low_risk,
        product_ids=product_ids,
        selected_product=product_id
    )


# ============================================================
# 15. WASTE PREDICTION PAGE
# ============================================================

@app.route("/waste")
def waste_page():

    waste_data = waste_df.to_dict(orient="records")

    high_count = int(
        (waste_df["Expiry_Risk"] == "High Risk").sum()
    )

    medium_count = int(
        (waste_df["Expiry_Risk"] == "Medium Risk").sum()
    )

    low_count = int(
        (waste_df["Expiry_Risk"] == "Low Risk").sum()
    )

    return render_template(
        "waste.html",
        waste_data=waste_data,
        high_count=high_count,
        medium_count=medium_count,
        low_count=low_count
    )


# ============================================================
# 16. REORDER PAGE WITH PRODUCT SELECTION
# ============================================================

@app.route("/reorder")
def reorder_page():

    product_id = request.args.get("product", "").strip()

    product_ids = sorted(
        reorder_df["Product ID"].unique().tolist()
    )

    if product_id in product_ids:

        selected_df = reorder_df[
            reorder_df["Product ID"] == product_id
        ]

    else:
        product_id = ""
        selected_df = reorder_df.iloc[0:0]

    reorder_data = selected_df.to_dict(orient="records")

    urgent_count = int(
        (selected_df["Reorder_Status"] == "Urgent Order").sum()
    )

    required_count = int(
        (selected_df["Reorder_Status"] == "Order Required").sum()
    )

    not_required_count = int(
        (selected_df["Reorder_Status"] == "Not Required").sum()
    )

    return render_template(
        "reorder.html",
        reorder_data=reorder_data,
        urgent_count=urgent_count,
        required_count=required_count,
        not_required_count=not_required_count,
        product_ids=product_ids,
        selected_product=product_id
    )


# ============================================================
# 17. DASHBOARD API
# ============================================================

@app.route("/api/dashboard")
def dashboard_api():

    product_id = request.args.get("product", "P0001")

    return jsonify(get_dashboard_data(product_id))


# ============================================================
# 18. DEMAND FORECAST API
# ============================================================

@app.route("/api/forecast/<product_id>")
def forecast_api(product_id):

    forecast = forecast_future_demand(product_id)

    if not forecast:
        return jsonify({
            "error": "Product not found or forecast unavailable"
        }), 404

    total = round(
        sum(x["predicted_demand"] for x in forecast), 2
    )

    return jsonify({
        "product_id": product_id,
        "forecast": forecast,
        "total_forecast": total
    })


# ============================================================
# 19. EXPIRY RISK API
# ============================================================

@app.route("/api/expiry")
def expiry_api():

    return jsonify({
        "total_products": len(expiry_df),
        "high_risk": int((expiry_df["Expiry_Risk"] == "High Risk").sum()),
        "medium_risk": int((expiry_df["Expiry_Risk"] == "Medium Risk").sum()),
        "low_risk": int((expiry_df["Expiry_Risk"] == "Low Risk").sum()),
        "expiry_predictions": expiry_df.to_dict(orient="records")
    })


# ============================================================
# 20. WASTE PREDICTION API
# ============================================================

@app.route("/api/waste")
def waste_api():

    return jsonify({
        "total_products": len(waste_df),
        "high_risk": int((waste_df["Expiry_Risk"] == "High Risk").sum()),
        "medium_risk": int((waste_df["Expiry_Risk"] == "Medium Risk").sum()),
        "low_risk": int((waste_df["Expiry_Risk"] == "Low Risk").sum()),
        "waste_predictions": waste_df.to_dict(orient="records")
    })


# ============================================================
# 21. REORDER RECOMMENDATION API
# ============================================================

@app.route("/api/reorder")
def reorder_api():

    return jsonify({
        "total_products": len(reorder_df),

        "urgent_count": int(
            (reorder_df["Reorder_Status"] == "Urgent Order").sum()
        ),

        "required_count": int(
            (reorder_df["Reorder_Status"] == "Order Required").sum()
        ),

        "not_required_count": int(
            (reorder_df["Reorder_Status"] == "Not Required").sum()
        ),

        "reorder_recommendations": reorder_df.to_dict(
            orient="records"
        )
    })


# ============================================================
# 22. RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":

    print("Dataset loaded successfully!")
    print("ML model loaded successfully!")
    print("Expiry Risk predictions loaded successfully!")
    print("Waste Prediction results loaded successfully!")
    print("Reorder Recommendations loaded successfully!")

    print("Starting Smart Inventory Intelligence System...")

    app.run(debug=True)
