import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Rain Prediction Australia", page_icon="🌧️", layout="wide")

@st.cache_resource
def load():
    return joblib.load("model.joblib")

b = load()
st.title("🌧️ Will it rain tomorrow?")
st.caption("Logistic regression trained on Australian weather observations")
predict_tab, insight_tab = st.tabs(["Predict", "Insights"])

with predict_tab:
    labels = {
        "MinTemp": "Min temperature (°C)", "MaxTemp": "Max temperature (°C)",
        "Rainfall": "Rainfall today (mm)", "WindGustSpeed": "Wind gust speed (km/h)",
        "WindSpeed9am": "Wind speed 9am (km/h)", "WindSpeed3pm": "Wind speed 3pm (km/h)",
        "Humidity9am": "Humidity 9am (%)", "Humidity3pm": "Humidity 3pm (%)",
        "Pressure9am": "Pressure 9am (hPa)", "Pressure3pm": "Pressure 3pm (hPa)",
        "Temp9am": "Temperature 9am (°C)", "Temp3pm": "Temperature 3pm (°C)",
    }
    with st.form("inputs"):
        cols = st.columns(3)
        row = {}
        for i, (name, options) in enumerate(b["options"].items()):
            row[name] = cols[i % 3].selectbox(name, options)
        for i, (name, median) in enumerate(b["medians"].items()):
            low, high = b["ranges"][name]
            row[name] = cols[(i + 1) % 3].number_input(labels.get(name, name), low, high, float(median))
        go = st.form_submit_button("Predict", type="primary")
    if go:
        row["RainToday"] = int(row["Rainfall"] > 1)  # dataset's definition of a rainy day
        p = b["model"].predict_proba(pd.DataFrame([row]))[0, 1]
        st.metric("Chance of rain tomorrow", f"{p:.0%}")
        st.progress(float(p))
        if p >= 0.5:
            st.info("Rain is likely. Carry an umbrella ☔")
        else:
            st.success("Rain is unlikely ☀️")

with insight_tab:
    for col, (name, value) in zip(st.columns(4), b["metrics"].items()):
        col.metric(name, f"{value:.3f}")
    st.subheader("Confusion matrix (test data)")
    st.table(pd.DataFrame(b["confusion"], index=["Actual: No rain", "Actual: Rain"],
                          columns=["Predicted: No rain", "Predicted: Rain"]))
    st.subheader("Rainy days by location (%)")
    st.bar_chart(b["by_location"])
    st.subheader("Rainy days by month (%)")
    st.line_chart(b["by_month"])
    st.subheader("Strongest model coefficients")
    st.caption("Positive pushes towards rain, negative away from it.")
    st.bar_chart(b["top_coef"], horizontal=True)
