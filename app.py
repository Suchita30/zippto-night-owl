from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

st.set_page_config(
    page_title="Zippto Night Owl | Business Performance",
    page_icon="🌙",
    layout="wide",
)

DATA_DIR = Path(__file__).resolve().parent
LAUNCH_IST = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")

CITY_LOOKUP = {
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "bengaluru": "Bengaluru",
    "blr": "Bengaluru",
    "bangalore": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
}


def standardize_city(values):
    return (
        values.astype("string")
        .str.strip()
        .str.lower()
        .map(CITY_LOOKUP)
    )


@st.cache_data(show_spinner="Loading and preparing Zippto data...")
def load_analysis(data_dir):
    data_dir = Path(data_dir)

    orders_raw = pd.read_csv(data_dir / "orders.csv")
    stores = pd.read_csv(data_dir / "stores.csv")
    experiment = pd.read_csv(data_dir / "experiment_assignment.csv")
    rider_cost = pd.read_csv(data_dir / "cost_rider_by_hour.csv")

    with open(data_dir / "cost_sheet.json", "r", encoding="utf-8") as file:
        cost_sheet = json.load(file)

    orders_raw["created_at"] = orders_raw["created_at"].astype("string")
    utc_rows = int(orders_raw["created_at"].str.endswith("Z", na=False).sum())

    orders = orders_raw.copy()
    orders["created_at_ist"] = pd.Series(
        pd.NaT,
        index=orders.index,
        dtype="datetime64[ns, Asia/Kolkata]",
    )

    legacy_mask = orders["source_system"].eq("legacy_pos")
    app_mask = orders["source_system"].eq("app")

    orders.loc[legacy_mask, "created_at_ist"] = pd.to_datetime(
        orders.loc[legacy_mask, "created_at"],
        format="mixed",
        errors="coerce",
        utc=True,
    ).dt.tz_convert("Asia/Kolkata")

    orders.loc[app_mask, "created_at_ist"] = pd.to_datetime(
        orders.loc[app_mask, "created_at"],
        format="mixed",
        errors="coerce",
    ).dt.tz_localize("Asia/Kolkata")

    if orders["created_at_ist"].isna().any():
        raise ValueError("Some order timestamps could not be converted to IST.")

    orders["city_clean"] = standardize_city(orders["city"])
    stores["city_clean"] = standardize_city(stores["city"])

    if orders["city_clean"].isna().any():
        bad_cities = orders.loc[orders["city_clean"].isna(), "city"].value_counts()
        raise ValueError(f"Unmapped city values found:\n{bad_cities}")

    orders["order_hour"] = orders["created_at_ist"].dt.hour
    orders["order_date"] = orders["created_at_ist"].dt.date
    orders["order_period"] = np.where(
        orders["order_hour"].between(0, 3),
        "Night",
        "Day",
    )

    raw_rows = len(orders)
    duplicate_rows_removed = int(orders.duplicated(subset=["order_id"]).sum())

    clean_orders = orders.drop_duplicates(
        subset=["order_id"],
        keep="first",
    ).copy()

    test_flag = clean_orders["is_test"].astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y"}
    )
    test_orders_excluded = int(test_flag.sum())
    clean_orders = clean_orders.loc[~test_flag].copy()

    clean_delivered = clean_orders.loc[
        clean_orders["status"].str.upper().eq("DELIVERED")
    ].copy()

    delivered_launch = clean_delivered.loc[
        clean_delivered["created_at_ist"] >= LAUNCH_IST
    ].copy()

    night_orders = delivered_launch.loc[
        delivered_launch["order_period"].eq("Night")
    ].copy()
    day_orders = delivered_launch.loc[
        delivered_launch["order_period"].eq("Day")
    ].copy()

    # Q2: net GMV by original delivered order city.
    original_order_city = delivered_launch[
        ["order_id", "city_clean"]
    ].rename(
        columns={
            "order_id": "original_order_id",
            "city_clean": "original_city",
        }
    )

    refunds = clean_orders.loc[
        clean_orders["status"].str.upper().eq("REFUNDED"),
        ["order_id", "gmv"],
    ].copy()
    refunds["original_order_id"] = refunds["order_id"].astype(str).str.replace(
        r"-R$", "", regex=True
    )

    refund_city = refunds.merge(
        original_order_city,
        on="original_order_id",
        how="inner",
        validate="many_to_one",
    )

    city_delivered_gmv = delivered_launch.groupby("city_clean")["gmv"].sum()
    city_refund_gmv = refund_city.groupby("original_city")["gmv"].sum()

    q2_city = pd.concat(
        [
            city_delivered_gmv.rename("delivered_gmv"),
            city_refund_gmv.rename("refund_gmv"),
        ],
        axis=1,
    ).fillna(0)
    q2_city["net_gmv"] = q2_city["delivered_gmv"] + q2_city["refund_gmv"]
    q2_city = q2_city.sort_values("net_gmv", ascending=False).reset_index(
        names="city"
    )

    # Q5: on-time delivery.
    delivered_launch["on_time"] = (
        delivered_launch["delivered_minutes"]
        <= delivered_launch["promised_minutes"]
    )
    delivery_summary = delivered_launch.groupby("order_period").agg(
        total_orders=("order_id", "count"),
        on_time_orders=("on_time", "sum"),
    )
    delivery_summary["on_time_pct"] = (
        delivery_summary["on_time_orders"] / delivery_summary["total_orders"] * 100
    )

    # Q6 and Q7: contribution margin and complete store-night fixed costs.
    gross_margin_rate = float(cost_sheet["gross_margin_on_goods"])
    packaging_cost = float(cost_sheet["packaging_cost_per_order"])
    store_cost_per_night = float(
        cost_sheet["night_store_cost_per_store_per_night_inr"]
    )

    rider_cost_map = rider_cost.set_index("hour")["rider_cost_per_order"]
    analysis = delivered_launch.copy()
    analysis["rider_cost"] = analysis["order_hour"].map(rider_cost_map)

    if analysis["rider_cost"].isna().any():
        raise ValueError("Rider cost is missing for one or more order hours.")

    analysis["net_revenue"] = (
        (analysis["gmv"] - analysis["discount"]) * gross_margin_rate
        + analysis["delivery_fee"]
    )
    analysis["packaging_cost"] = packaging_cost

    last_dataset_date = clean_orders.loc[
        clean_orders["created_at_ist"] >= LAUNCH_IST,
        "created_at_ist",
    ].max().date()

    night_dates = pd.date_range(
        start=LAUNCH_IST.date(),
        end=last_dataset_date,
        freq="D",
    ).date

    night_enabled_stores = stores.loc[
        stores["night_enabled"].astype(str).str.strip().str.lower().isin(
            {"true", "1", "yes", "y"}
        ),
        ["store_id", "city_clean"],
    ].copy()

    store_nights = night_enabled_stores.merge(
        pd.DataFrame({"order_date": night_dates}),
        how="cross",
    )

    night_analysis = analysis.loc[
        analysis["order_period"].eq("Night")
    ].copy()

    store_order_counts = night_analysis.groupby(
        ["store_id", "order_date"]
    ).size().rename("night_order_count").reset_index()

    store_nights = store_nights.merge(
        store_order_counts,
        on=["store_id", "order_date"],
        how="left",
        validate="one_to_one",
    )
    store_nights["night_order_count"] = (
        store_nights["night_order_count"].fillna(0).astype(int)
    )
    store_nights["store_night_cost"] = store_cost_per_night

    day_analysis = analysis.loc[
        analysis["order_period"].eq("Day")
    ].copy()

    day_margin = (
        day_analysis["net_revenue"].sum()
        - day_analysis["rider_cost"].sum()
        - day_analysis["packaging_cost"].sum()
    )
    night_margin = (
        night_analysis["net_revenue"].sum()
        - night_analysis["rider_cost"].sum()
        - night_analysis["packaging_cost"].sum()
        - store_nights["store_night_cost"].sum()
    )

    margin_summary = pd.DataFrame(
        {
            "period": ["Day", "Night"],
            "orders": [len(day_analysis), len(night_analysis)],
            "total_margin": [day_margin, night_margin],
            "margin_per_order": [
                day_margin / len(day_analysis),
                night_margin / len(night_analysis),
            ],
        }
    )

    city_night = night_analysis.groupby("city_clean").agg(
        total_orders=("order_id", "count"),
        net_revenue=("net_revenue", "sum"),
        rider_cost=("rider_cost", "sum"),
        packaging_cost=("packaging_cost", "sum"),
    )

    city_store_cost = store_nights.groupby("city_clean")[
        "store_night_cost"
    ].sum()

    city_night["night_store_cost"] = city_store_cost.reindex(
        city_night.index
    ).fillna(0)

    city_night["total_margin"] = (
        city_night["net_revenue"]
        - city_night["rider_cost"]
        - city_night["packaging_cost"]
        - city_night["night_store_cost"]
    )
    city_night["margin_per_order"] = (
        city_night["total_margin"] / city_night["total_orders"]
    )
    city_night = city_night.sort_values("margin_per_order").reset_index(
        names="city"
    )

    # Q8: repeat customers among customers with at least one Night order.
    night_customer_counts = night_analysis.groupby("customer_id").size()
    total_night_customers = int(night_customer_counts.size)
    repeat_night_customers = int((night_customer_counts >= 2).sum())
    repeat_rate = repeat_night_customers / total_night_customers * 100

    # Q9: refund rate attributed to the original delivered order's period.
    original_period = delivered_launch[
        ["order_id", "order_period"]
    ].rename(
        columns={
            "order_id": "original_order_id",
            "order_period": "original_order_period",
        }
    )
    refunds_period = refunds.merge(
        original_period,
        on="original_order_id",
        how="inner",
        validate="many_to_one",
    )

    period_gmv = delivered_launch.groupby("order_period")["gmv"].sum()
    period_refunds = refunds_period.groupby(
        "original_order_period"
    )["gmv"].sum().abs()

    refund_summary = pd.concat(
        [
            period_gmv.rename("total_gmv"),
            period_refunds.rename("refunded_gmv"),
        ],
        axis=1,
    ).fillna(0)
    refund_summary["refund_rate_pct"] = (
        refund_summary["refunded_gmv"] / refund_summary["total_gmv"] * 100
    )

    # Q12: assigned-user denominator includes users with zero Night orders.
    experiment["assigned_at"] = pd.to_datetime(
        experiment["assigned_at"],
        errors="coerce",
    )
    if experiment["customer_id"].duplicated().any():
        raise ValueError("Experiment assignment has duplicate customer IDs.")
    if experiment["assigned_at"].isna().any():
        raise ValueError("Experiment assignment has invalid assigned_at values.")

    experiment["assigned_at_ist"] = experiment["assigned_at"].dt.tz_localize(
        "Asia/Kolkata"
    )
    experiment_launch = experiment.loc[
        experiment["assigned_at_ist"]
        <= pd.Timestamp(last_dataset_date).tz_localize("Asia/Kolkata")
    ].copy()

    user_night_orders = experiment_launch[
        ["customer_id", "experiment_group", "assigned_at_ist"]
    ].merge(
        night_analysis[["customer_id", "order_id", "created_at_ist"]],
        on="customer_id",
        how="left",
    )

    eligible_night = user_night_orders.loc[
        user_night_orders["order_id"].notna()
        & (
            user_night_orders["created_at_ist"]
            >= user_night_orders["assigned_at_ist"]
        )
    ]

    user_night_counts = eligible_night.groupby("customer_id").size().rename(
        "night_orders"
    )

    user_experiment = experiment_launch[
        ["customer_id", "experiment_group"]
    ].merge(
        user_night_counts,
        left_on="customer_id",
        right_index=True,
        how="left",
        validate="one_to_one",
    )
    user_experiment["night_orders"] = (
        user_experiment["night_orders"].fillna(0).astype(int)
    )

    experiment_summary = user_experiment.groupby("experiment_group").agg(
        assigned_users=("customer_id", "nunique"),
        night_orders=("night_orders", "sum"),
        night_orders_per_user=("night_orders", "mean"),
    )

    control_rate = experiment_summary.loc[
        "control", "night_orders_per_user"
    ]
    free_rate = experiment_summary.loc[
        "free_delivery", "night_orders_per_user"
    ]
    experiment_lift = (free_rate / control_rate - 1) * 100

    control_values = user_experiment.loc[
        user_experiment["experiment_group"].eq("control"),
        "night_orders",
    ].to_numpy()
    free_values = user_experiment.loc[
        user_experiment["experiment_group"].eq("free_delivery"),
        "night_orders",
    ].to_numpy()

    welch = stats.ttest_ind(
        free_values,
        control_values,
        equal_var=False,
        alternative="two-sided",
    )

    difference = free_values.mean() - control_values.mean()
    free_var = free_values.var(ddof=1)
    control_var = control_values.var(ddof=1)
    free_n = len(free_values)
    control_n = len(control_values)
    standard_error = np.sqrt(free_var / free_n + control_var / control_n)

    df_num = (free_var / free_n + control_var / control_n) ** 2
    df_den = (
        (free_var / free_n) ** 2 / (free_n - 1)
        + (control_var / control_n) ** 2 / (control_n - 1)
    )
    welch_df = df_num / df_den
    critical = stats.t.ppf(0.975, welch_df)
    ci_low = difference - critical * standard_error
    ci_high = difference + critical * standard_error

    results = {
        "raw_rows": raw_rows,
        "duplicate_rows_removed": duplicate_rows_removed,
        "test_orders_excluded": test_orders_excluded,
        "clean_delivered_orders": len(clean_delivered),
        "utc_rows": utc_rows,
        "missing_timestamps": int(orders["created_at_ist"].isna().sum()),
        "launch_orders": len(delivered_launch),
        "night_orders": len(night_orders),
        "day_orders": len(day_orders),
        "night_share": len(night_orders) / len(delivered_launch) * 100,
        "aov": delivered_launch.groupby("order_period")["gmv"].mean(),
        "delivery": delivery_summary,
        "margin": margin_summary,
        "city_gmv": q2_city,
        "city_night_margin": city_night,
        "repeat_rate": repeat_rate,
        "night_customers": total_night_customers,
        "repeat_customers": repeat_night_customers,
        "refunds": refund_summary,
        "experiment": experiment_summary,
        "experiment_lift": experiment_lift,
        "experiment_ci": (ci_low, ci_high),
        "experiment_p": float(welch.pvalue),
        "store_nights": len(store_nights),
        "zero_order_store_nights": int(
            (store_nights["night_order_count"] == 0).sum()
        ),
        "night_store_cost": float(store_nights["store_night_cost"].sum()),
        "last_dataset_date": last_dataset_date,
        "final_answers": pd.DataFrame(
            [
                ["Q1", "Cleaned delivered orders across all 16 weeks", f"{len(clean_delivered):,}"],
                ["Q2", "Highest net GMV city since launch", f"{q2_city.iloc[0]['city']} — ₹{q2_city.iloc[0]['net_gmv']:,.2f}"],
                ["Q3", "Night order share since launch", f"{len(night_orders) / len(delivered_launch) * 100:.2f}%"],
                ["Q4", "Day AOV", f"₹{delivered_launch.loc[delivered_launch['order_period'].eq('Day'), 'gmv'].mean():,.2f}"],
                ["Q4", "Night AOV", f"₹{delivered_launch.loc[delivered_launch['order_period'].eq('Night'), 'gmv'].mean():,.2f}"],
                ["Q5", "Day on-time delivery", f"{delivery_summary.loc['Day', 'on_time_pct']:.2f}%"],
                ["Q5", "Night on-time delivery", f"{delivery_summary.loc['Night', 'on_time_pct']:.2f}%"],
                ["Q6", "Day contribution margin per order", f"₹{margin_summary.loc[margin_summary['period'].eq('Day'), 'margin_per_order'].iloc[0]:,.2f}"],
                ["Q6", "Night contribution margin per order", f"₹{margin_summary.loc[margin_summary['period'].eq('Night'), 'margin_per_order'].iloc[0]:,.2f}"],
                ["Q7", "Worst city by Night margin per order", f"{city_night.iloc[0]['city']} — ₹{city_night.iloc[0]['margin_per_order']:,.2f}"],
                ["Q8", "Night repeat rate", f"{repeat_rate:.2f}%"],
                ["Q9", "Day refund rate", f"{refund_summary.loc['Day', 'refund_rate_pct']:.2f}%"],
                ["Q9", "Night refund rate", f"{refund_summary.loc['Night', 'refund_rate_pct']:.2f}%"],
                ["Q10", "Duplicate rows removed", f"{duplicate_rows_removed:,}"],
                ["Q11", "Raw UTC timestamp rows", f"{utc_rows:,}"],
                ["Q12", "Free-delivery lift in Night orders per assigned user", f"{experiment_lift:.2f}%"],
            ],
            columns=["Question", "Metric", "Result"],
        ),
    }

    return results


st.title("🌙 Zippto Night Owl")
st.caption(
    "Business performance dashboard | India AI Open — Round 2 | "
    "Analysis period: 28 September–23 November 2026"
)

try:
    data = load_analysis(str(DATA_DIR))
except Exception as error:
    st.error(f"Dashboard could not load the project data: {error}")
    st.info(
        "Keep app.py, orders.csv, stores.csv, experiment_assignment.csv, "
        "cost_rider_by_hour.csv and cost_sheet.json in the same folder."
    )
    st.stop()

city_options = ["All cities"] + sorted(data["city_gmv"]["city"].tolist())
selected_city = st.sidebar.selectbox("City filter", city_options)
st.sidebar.markdown("---")
st.sidebar.caption("Definitions")
st.sidebar.write("Night: orders placed from 00:00 to 03:59 IST.")
st.sidebar.write("Launch: 28 September 2026 onward.")
st.sidebar.write("Operational metrics use cleaned, non-test, delivered orders.")

st.subheader("Executive overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Delivered orders since launch", f"{data['launch_orders']:,}")
m2.metric("Night order share", f"{data['night_share']:.2f}%")
m3.metric("Day contribution / order", f"₹{data['margin'].loc[data['margin']['period'].eq('Day'), 'margin_per_order'].iloc[0]:.2f}")
m4.metric("Night contribution / order", f"₹{data['margin'].loc[data['margin']['period'].eq('Night'), 'margin_per_order'].iloc[0]:.2f}")

st.markdown(
    "Night demand shows strong repeat behaviour and faster on-time performance, "
    "but night contribution margin remains negative after fixed store costs."
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Night vs Day", "City economics", "Customers & experiment", "Data quality & answers"]
)

with tab1:
    st.subheader("Night vs Day performance")
    left, right = st.columns(2)

    aov_df = pd.DataFrame(
        {
            "Period": ["Day", "Night"],
            "Average order value": [
                data["aov"].loc["Day"],
                data["aov"].loc["Night"],
            ],
        }
    )
    with left:
        st.plotly_chart(
            px.bar(
                aov_df,
                x="Period",
                y="Average order value",
                color="Period",
                title="Average order value (₹)",
                text_auto=".2f",
            ),
            use_container_width=True,
        )

    delivery_df = data["delivery"].reset_index()
    with right:
        st.plotly_chart(
            px.bar(
                delivery_df,
                x="order_period",
                y="on_time_pct",
                color="order_period",
                title="On-time delivery (%)",
                labels={"order_period": "Period", "on_time_pct": "On-time (%)"},
                text_auto=".2f",
            ),
            use_container_width=True,
        )

    margin_plot = data["margin"].copy()
    st.plotly_chart(
        px.bar(
            margin_plot,
            x="period",
            y="margin_per_order",
            color="period",
            title="Contribution margin per order (₹)",
            labels={"period": "Period", "margin_per_order": "Margin per order (₹)"},
            text_auto=".2f",
        ),
        use_container_width=True,
    )

    refund_plot = data["refunds"].reset_index()
    refund_plot = refund_plot.rename(columns={"index": "order_period"})
    st.plotly_chart(
        px.bar(
            refund_plot,
            x="order_period",
            y="refund_rate_pct",
            color="order_period",
            title="Refund rate by original order period (%)",
            labels={"order_period": "Period", "refund_rate_pct": "Refund rate (%)"},
            text_auto=".2f",
        ),
        use_container_width=True,
    )

with tab2:
    st.subheader("City performance")
    city_gmv_view = data["city_gmv"].copy()
    city_margin_view = data["city_night_margin"].copy()

    if selected_city != "All cities":
        city_gmv_view = city_gmv_view.loc[
            city_gmv_view["city"].eq(selected_city)
        ]
        city_margin_view = city_margin_view.loc[
            city_margin_view["city"].eq(selected_city)
        ]

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.bar(
                city_gmv_view.sort_values("net_gmv"),
                x="net_gmv",
                y="city",
                orientation="h",
                title="Net GMV by city (₹)",
                labels={"net_gmv": "Net GMV (₹)", "city": "City"},
                text_auto=",.0f",
            ),
            use_container_width=True,
        )
    with right:
        st.plotly_chart(
            px.bar(
                city_margin_view.sort_values("margin_per_order"),
                x="margin_per_order",
                y="city",
                orientation="h",
                title="Night contribution margin per order (₹)",
                labels={"margin_per_order": "Margin per order (₹)", "city": "City"},
                text_auto=".2f",
            ),
            use_container_width=True,
        )

    st.markdown("**Net GMV detail**")
    st.dataframe(
        city_gmv_view.style.format(
            {
                "delivered_gmv": "₹{:,.2f}",
                "refund_gmv": "₹{:,.2f}",
                "net_gmv": "₹{:,.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Night contribution margin detail**")
    st.dataframe(
        city_margin_view.style.format(
            {
                "net_revenue": "₹{:,.2f}",
                "rider_cost": "₹{:,.2f}",
                "packaging_cost": "₹{:,.2f}",
                "night_store_cost": "₹{:,.2f}",
                "total_margin": "₹{:,.2f}",
                "margin_per_order": "₹{:,.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

with tab3:
    st.subheader("Customer behaviour and experiment")
    c1, c2, c3 = st.columns(3)
    c1.metric("Night repeat rate", f"{data['repeat_rate']:.2f}%")
    c2.metric("Night customers", f"{data['night_customers']:,}")
    c3.metric("Repeat Night customers", f"{data['repeat_customers']:,}")

    experiment_view = data["experiment"].reset_index()
    st.plotly_chart(
        px.bar(
            experiment_view,
            x="experiment_group",
            y="night_orders_per_user",
            color="experiment_group",
            title="Night orders per assigned user",
            labels={
                "experiment_group": "Experiment group",
                "night_orders_per_user": "Night orders per user",
            },
            text_auto=".3f",
        ),
        use_container_width=True,
    )
    st.dataframe(
        experiment_view.style.format(
            {"night_orders_per_user": "{:.4f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.metric("Free-delivery lift", f"+{data['experiment_lift']:.2f}%")
    ci_low, ci_high = data["experiment_ci"]
    st.write(
        f"95% confidence interval for the difference in Night orders per assigned "
        f"user: {ci_low:.3f} to {ci_high:.3f}."
    )
    st.write(f"Welch t-test p-value: {data['experiment_p']:.4g}.")
    st.caption(
        "The lift measures order frequency, not incremental profit. "
        "Evaluate delivery-fee subsidy and contribution impact before scaling."
    )

with tab4:
    st.subheader("Data quality checks")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Raw order rows", f"{data['raw_rows']:,}")
    d2.metric("Duplicate rows removed", f"{data['duplicate_rows_removed']:,}")
    d3.metric("Test orders excluded", f"{data['test_orders_excluded']:,}")
    d4.metric("UTC timestamp rows", f"{data['utc_rows']:,}")

    d5, d6, d7, d8 = st.columns(4)
    d5.metric("Clean delivered orders", f"{data['clean_delivered_orders']:,}")
    d6.metric("Unparsed timestamps", f"{data['missing_timestamps']:,}")
    d7.metric("Night store-nights", f"{data['store_nights']:,}")
    d8.metric("Zero-order store-nights", f"{data['zero_order_store_nights']:,}")

    st.write(
        f"Total fixed Night store cost included: ₹{data['night_store_cost']:,.2f}"
    )
    st.subheader("Final answers — all 12 questions")
    st.dataframe(
        data["final_answers"],
        use_container_width=True,
        hide_index=True,
    )
    csv_bytes = data["final_answers"].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Q1–Q12 answer table",
        data=csv_bytes,
        file_name="zippto_final_answers.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Source: supplied Zippto Night Owl v1.1 dataset. "
    "All dashboard metrics are calculated from the source files when the app loads."
)
