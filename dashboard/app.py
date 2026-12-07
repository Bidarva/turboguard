"""TurboGuard fleet view: which engines need maintenance first?

    streamlit run dashboard/app.py          # API_URL defaults to http://127.0.0.1:8000
"""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

DATA = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/test_FD001.txt"
COLS = ["unit", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
COLORS = {"urgent": "#ec4647", "plan maintenance": "#f2a600", "healthy": "#00b894"}


def api_url() -> str:
    try:
        url = st.secrets.get("API_URL", "")
    except Exception:
        url = ""
    return (url or os.getenv("API_URL", "http://127.0.0.1:8000")).rstrip("/")


@st.cache_data(show_spinner=False)
def load_fleet() -> pd.DataFrame:
    return pd.read_csv(DATA, sep=r"\s+", header=None, names=COLS)


@st.cache_data(show_spinner=False, ttl=300)
def score(url: str, payload: dict) -> dict:
    r = requests.post(f"{url}/predict/fleet", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()


st.set_page_config(page_title="TurboGuard", page_icon="🛠️", layout="wide")
st.title("TurboGuard: which engines need maintenance first?")
st.caption("100 turbofan engines from NASA's C-MAPSS data. The model predicts remaining useful life "
           "(in flight cycles) with a 90% range; advice is based on the lower end of the range.")

df = load_fleet()
url = api_url()
payload = {"engines": [{"engine_id": f"engine-{u}", "readings": g[SENSORS].tail(30).round(4).to_dict("records")}
                       for u, g in df.groupby("unit")]}
try:
    with st.spinner("Scoring the fleet..."):
        res = score(url, payload)
except requests.RequestException as e:
    st.error(f"Could not reach the API at {url}. Start it with `uvicorn api.main:app` or set API_URL. ({e})")
    st.stop()

fleet = pd.DataFrame(res["engines"])
s = res["summary"]
c1, c2, c3 = st.columns(3)
c1.metric("Urgent (under ~20 cycles)", s["urgent"])
c2.metric("Plan maintenance (under ~50)", s["plan maintenance"])
c3.metric("Healthy", s["healthy"])

st.subheader("Most urgent engines")
top = fleet.head(20)
bars = alt.Chart(top).mark_bar(cornerRadiusEnd=4, height=12).encode(
    y=alt.Y("engine_id:N", sort=None, title=None),
    x=alt.X("lower:Q", title="Remaining life, lower end of 90% range (cycles)"),
    color=alt.Color("status:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                    legend=alt.Legend(orient="top", title=None)),
    tooltip=["engine_id", "status", alt.Tooltip("rul_cycles", title="predicted"), "lower", "upper"],
)
st.altair_chart(bars, width="stretch")

with st.expander("All engines"):
    st.dataframe(fleet, hide_index=True, width="stretch")

st.subheader("Model health")
d = requests.get(f"{url}/drift", timeout=10).json()
m = requests.get(f"{url}/model", timeout=10).json()
a, b = st.columns(2)
a.metric("Serving model", f"{m['champion']} v{m['version']}", f"±{m['conformal_radius']:.0f} cycles at 90%")
if d["status"] == "collecting":
    b.metric("Data drift", "collecting data", f"{d['rows']} / {d['needed']} rows")
else:
    b.metric("Data drift", d["status"], f"max PSI {d['max_psi']} ({d['worst_sensor']})", delta_color="off")
st.caption(f"API: {url} · Code: github.com/Bidarva/turboguard")
