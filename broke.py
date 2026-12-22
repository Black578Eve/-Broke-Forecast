import pandas as pd
import streamlit as st
from datetime import date, timedelta
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

st.title("🚧 Broke Forecast: Salary Survival Predictor")
st.caption("Forecasting how many days your salary will last")

data = {
    'salary':    [50000, 50000, 50000, 100000, 100000, 100000, 100000, 100000, 150000, 150000, 80000, 80000],
    'food':      [1500, 1500, 2500, 2000, 2000, 2000, 1500, 3000, 2000, 3000, 1500, 2500],
    'transport': [500, 500, 1000, 500, 1700, 3000, 500, 1000, 1000, 2000, 500, 1500],
    'data':      [1500, 2000, 2000, 7000, 7000, 7000, 1500, 2000, 2000, 3000, 1500, 2000],
    'days':      [23, 22, 13, 29, 21, 17, 31, 20, 31, 24, 31, 17]
}

df = pd.DataFrame(data)
df['data'] = df['data'] / 7
with st.expander("See training data"):
    st.dataframe(df)

X = df[['salary', 'food', 'transport', 'data']]
y = df['days']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

mae = mean_absolute_error(y_test, model.predict(X_test))
st.write("MAE:", round(mae, 2), "days")

model.fit(X, y)

currency = st.selectbox("Currency", ["₦", "$", "£", "€", "KSh", "GH₵"])

salary = st.slider("Monthly Salary (₦)", 30000, 200000, 100000, step=5000)
food = st.slider("Daily Food Spend (₦)", 500, 5000, 2000, step=100)
transport = st.slider("Transport Per Day (₦)", 0, 3000, 500, step=100)
data_per_week = st.slider("Data Per Week (₦)", 500, 7000, 7000, step=500)

if st.button("Predict"):
    days = int(round(model.predict([[salary, food, transport, data_per_week / 7]])[0]))
    broke_date = date.today() + timedelta(days=days)
    st.success(f"✅You will be broke in {days} days")
    st.write("💀Broke date:", broke_date.strftime("%A, %d %B %Y"))