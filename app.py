import streamlit as st
import pandas as pd
import joblib

# Load model and accuracy
model = joblib.load("iris_model.pkl")
accuracy = joblib.load("accuracy.pkl")

# Load dataset
df = pd.read_csv("Iris.csv")

# Page Title
st.title("🌸 Iris Flower Prediction System")

st.markdown("""
This application predicts the species of an Iris flower based on its measurements.
""")

# Sidebar
st.sidebar.header("📊 Model Information")
st.sidebar.success(f"Accuracy: {accuracy*100:.2f}%")

# Input Section
st.header("🌼 Enter Flower Measurements")

sepal_length = st.slider(
    "Sepal Length (cm)",
    4.0, 8.0, 5.5
)

sepal_width = st.slider(
    "Sepal Width (cm)",
    2.0, 4.5, 3.0
)

petal_length = st.slider(
    "Petal Length (cm)",
    1.0, 7.0, 4.0
)

petal_width = st.slider(
    "Petal Width (cm)",
    0.1, 3.0, 1.0
)

# Prediction
if st.button("🔍 Predict"):

    prediction = model.predict([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    st.success(f"Predicted Species: {prediction[0]}")

    col1, col2 = st.columns([1, 1])

    with col1:

        if prediction[0] == "Iris-setosa":
            st.image(
                "images/setosa.jpg",
                caption="Iris Setosa",
                width=350
            )

        elif prediction[0] == "Iris-versicolor":
            st.image(
                "images/versicolor.jpg",
                caption="Iris Versicolor",
                width=350
            )

        elif prediction[0] == "Iris-virginica":
            st.image(
                "images/virginica.jpg",
                caption="Iris Virginica",
                width=350
            )

    with col2:

        if prediction[0] == "Iris-setosa":
            st.info("""
🌸 Iris Setosa

• Small petals
• Broad sepals
• Easy to identify
• Commonly found in colder regions
            """)

        elif prediction[0] == "Iris-versicolor":
            st.info("""
🌺 Iris Versicolor

• Medium-sized petals
• Purple-blue flowers
• Found in wetlands
• Popular ornamental flower
            """)

        elif prediction[0] == "Iris-virginica":
            st.info("""
🌼 Iris Virginica

• Large petals
• Tall plants
• Deep violet flowers
• Native to North America
            """)

# Dataset Preview
st.header("📋 Dataset Preview")
st.dataframe(df.head())

# Dataset Information
st.header("📈 Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

st.write("### Species Count")
st.dataframe(
    df["Species"].value_counts().reset_index().rename(
        columns={"index": "Species", "Species": "Count"}
    )
)

# Dataset Statistics
st.header("📊 Dataset Statistics")
st.dataframe(df.describe())

# Footer
st.markdown("---")
st.markdown(
    "Developed by **Yesubabu Challa** | Machine Learning Project"
)