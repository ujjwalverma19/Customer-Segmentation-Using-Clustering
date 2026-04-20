import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

# Page Config
st.set_page_config(page_title="Advanced Cluster Lab", layout="wide")

st.title("🧪 Multi-Algorithm Clustering Lab")
st.markdown("Experiment with different clustering techniques to find the best fit for your data.")

# --- 1. Sidebar for Setup ---
st.sidebar.header("📁 Data Source")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

    if len(numeric_cols) < 2:
        st.error("Need at least 2 numeric columns!")
    else:
        # Feature Selection
        st.sidebar.header("🎯 Feature Selection")
        col_x = st.sidebar.selectbox("X-Axis (e.g., Income)", numeric_cols, index=0)
        col_y = st.sidebar.selectbox("Y-Axis (e.g., Spend)", numeric_cols, index=1)
        
        # --- MODEL SELECTION ---
        st.sidebar.header("🤖 Algorithm Settings")
        algo = st.sidebar.selectbox("Choose Algorithm", 
                                    ["K-Means", "DBSCAN", "Hierarchical (Agglomerative)"])

        # Dynamic Sidebar Parameters based on Algorithm
        if algo == "K-Means":
            st.sidebar.info("Best for: Spherical, well-separated clusters.")
            k_val = st.sidebar.slider("Number of Clusters (K)", 2, 10, 5)
            model = KMeans(n_clusters=k_val, init='k-means++', random_state=42)
            
        elif algo == "DBSCAN":
            st.sidebar.info("Best for: Discovering outliers and non-linear shapes.")
            eps_val = st.sidebar.slider("Epsilon (Radius)", 0.1, 2.0, 0.5)
            min_samples = st.sidebar.slider("Min Samples (Density)", 1, 10, 5)
            model = DBSCAN(eps=eps_val, min_samples=min_samples)
            
        elif algo == "Hierarchical (Agglomerative)":
            st.sidebar.info("Best for: Understanding nested relationships (Tree-like).")
            k_val = st.sidebar.slider("Number of Clusters", 2, 10, 5)
            model = AgglomerativeClustering(n_clusters=k_val)

        # --- 2. Clustering Execution ---
        try:
            X_raw = df[[col_x, col_y]].dropna()
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_raw)
            
            # Predict
            labels = model.fit_predict(X_scaled)
            
            # Assign labels back (handling -1 for DBSCAN outliers)
            df_plot = df.loc[X_raw.index].copy()
            df_plot['Segment'] = [f"Noise" if x == -1 else f"Cluster {x}" for x in labels]

            # --- 3. Visualization ---
            col_main1, col_main2 = st.columns([1, 2])
            
            with col_main1:
                st.subheader("📋 Segment Counts")
                st.write(df_plot['Segment'].value_counts())
                st.dataframe(df_plot.head(10))

            with col_main2:
                st.subheader(f"Visualization: {algo}")
                fig = px.scatter(df_plot, x=col_x, y=col_y, color='Segment',
                                 hover_data=df_plot.columns,
                                 template='plotly_dark',
                                 color_discrete_sequence=px.colors.qualitative.Vivid)
                st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"Computation Error: {e}")
else:
    st.info("Please upload a CSV to begin.")