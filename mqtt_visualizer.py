
import streamlit as st


st.set_page_config(page_title=" Visualisation Dashboard", layout="wide")

import pandas as pd

# Optional: Hide Streamlit default padding/header/footer
st.markdown(
    """<style>
        .main { padding-top: 0rem !important; }
        header, footer { visibility: hidden; }
    </style>""",
    unsafe_allow_html=True
)

# Title
st.title("Machine Data Dashboard")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("3_25_expanded.csv")
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    return df

df = load_data()
sample_df = df.head(500)


row1_col1, row1_col2 = st.columns(2)

with row1_col1:
    st.subheader("Spindle RPM Over Time")
    st.line_chart(sample_df.set_index("Timestamp")["Spindle RPM (read only)"], height=300)

with row1_col2:
    st.subheader("Tool Changes Distribution")
    tool_change_counts = sample_df["Tool Changes (total)"].value_counts().sort_index()
    st.bar_chart(tool_change_counts, height=300)


row2_col1, row2_col2 = st.columns([2, 1])

with row2_col1:
    st.subheader("Max Axis Load Comparison")
    axis_loads = sample_df[["Max axis load for X", "Max axis load for Y", "Max axis load for Z"]]
    st.line_chart(axis_loads, height=300)

with row2_col2:
    st.subheader("Summary Metrics")
    st.metric("Max Spindle RPM", f"{df['Spindle RPM (read only)'].max():,.0f}")
    st.metric("Total Tool Changes", f"{df['Tool Changes (total)'].sum():,}")
    st.metric("Max Vibration (Tool 10)", f"{df['Max recorded vibrations of tool 10'].max():.2f}")


st.caption("Data shown from first 500 rows of uploaded CSV.")
