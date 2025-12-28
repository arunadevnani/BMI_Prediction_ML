import streamlit as st
import pandas as pd 
from sklearn.linear_model import LogisticRegression

st.title("BMI Prediction App")

# Read CSV
df = pd.read_csv("bmi.csv")

st.subheader("BMI Dataset")
st.dataframe(df)

# model
model = LogisticRegression()
X = df[["Height", "Weight"]]
Y = df["BMI"]

model.fit(X,Y)

# Input
height = st.number_input("Enter Height(CM):", 150, 500 )
weight = st.number_input("Enter Weight:", 20, 200)

pred = model.predict([[height,weight]])

st.write("Weight:", height)
st.write("Height:", weight)
if st.button("Calculate BMI"):
    st.write("Predicted BMI:",round(pred[0]))


