import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from automl import run_automl

st.set_page_config(page_title="AutoML Pro", layout="wide")
st.title("🤖 Advanced AutoML System")

file = st.file_uploader("Upload CSV", type=["csv"])

if file:
    df = pd.read_csv(file)

    st.dataframe(df.head())
    st.write("Shape:", df.shape)

    target = df.columns[-1]
    st.info(f"🎯 Target: {target}")

    problem = st.selectbox("Problem Type", ["Auto", "Classification", "Regression"])
    epochs = st.slider("ANN Epochs", 5, 50, 10)
    batch = st.slider("Batch Size", 8, 128, 32)

    if st.button("🚀 Run AutoML"):

        results, best_model, best_name, problem_type, preprocessor, le, dropped_cols = run_automl(
            df, target, problem, epochs, batch
        )

        st.success(f"Problem Type: {problem_type}")

        st.warning(f"Dropped Columns (>40% null): {dropped_cols}")

        # Leaderboard
        leaderboard = pd.DataFrame(results.items(), columns=["Model", "Score"])
        leaderboard = leaderboard.sort_values(by="Score", ascending=False)

        st.subheader("📊 Leaderboard")
        st.dataframe(leaderboard)

        # Chart
        fig, ax = plt.subplots()
        ax.barh(leaderboard["Model"], leaderboard["Score"])
        ax.invert_yaxis()
        st.pyplot(fig)

        st.subheader("🏆 Best Model")
        st.write(best_name)

        # Save
        if best_name == "ANN":
            best_model.save("best_ann_model")
            joblib.dump(preprocessor, "preprocessor.pkl")
        else:
            joblib.dump(best_model, "best_model.pkl")

        st.success("✅ Model Saved!")