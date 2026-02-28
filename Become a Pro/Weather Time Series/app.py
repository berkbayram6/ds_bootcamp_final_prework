import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings("ignore")

st.title("🌦️ Climate Submission Generator ")
st.write("Test amaçlı Csv dosyaları File/src dosyası içindedir.")

horizon = 36

history_file = st.file_uploader("History CSV (climate_test.csv)", type=["csv"])
template_file = st.file_uploader("Template CSV (climate_for_bw_onecol.csv)", type=["csv"])

if history_file and template_file:
    df_history = pd.read_csv(history_file, index_col=0)
    df_sub = pd.read_csv(template_file)

    t
    df_ts = df_history.drop(columns=[df_history.columns[0]]).T   
    df_ts.index = pd.date_range("1948-01-01", periods=len(df_ts), freq="MS")

    
    df_ts = df_ts.astype(str).apply(lambda x: x.str.strip().str.replace(",", ".", regex=False))
    df_ts = df_ts.apply(pd.to_numeric, errors="coerce").interpolate(limit_direction="both").bfill().ffill()

    
    r_id = df_sub["Id"].astype(str).apply(lambda x: x.rsplit("_", 1)[0]).unique()

    
    if "gp6030" not in df_ts.columns and "gp00" in df_ts.columns:
        df_ts["gp6030"] = df_ts["gp00"]

    
    pred_map = {}

    if st.button("🚀 Tahminleri üret"):
        for col in r_id:
            if col not in df_ts.columns:
                continue

            series = df_ts[col]
            try:
                model = SARIMAX(series, order=(1,1,1), seasonal_order=(1,1,1,12),
                                enforce_stationarity=False, enforce_invertibility=False)
                fit = model.fit(disp=False)
                forecast = fit.forecast(steps=horizon)
            except:
                # fallback: son 12 ayı tekrar et
                forecast = np.tile(series.iloc[-12:].values, 3)[:horizon]

            for step, val in enumerate(forecast, start=1):
                pred_map[f"{col}_{step}"] = float(val)

        df_sub["Predicted"] = df_sub["Id"].map(pred_map).fillna(0)

        st.success("submission hazır ✅")
        st.dataframe(df_sub.head(20))

        st.download_button(
            "⬇️ submission.csv indir",
            data=df_sub.to_csv(index=False).encode("utf-8"),
            file_name="submission.csv",
            mime="text/csv"
        )