import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from datetime import date, timedelta
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

st.title("🚧 Broke Forecast: Salary Survival Predictor")
st.caption("Forecasting how many days your salary will last")

data = {
    'salary':    [50000, 50000, 80000, 100000, 100000, 100000, 150000, 150000, 80000, 80000, 50000, 100000, 100000, 100000, 100000, 100000],
    'food':      [1500, 1000, 2500, 2000, 1500, 500, 3000, 2500, 2000, 1500, 2000, 3000, 500, 500, 500, 500],
    'transport': [500, 500, 1700, 500, 3000, 3000, 2000, 500, 1000, 500, 3000, 2000, 3000, 3000, 3000, 3000],
    'data':      [1500, 2000, 2000, 7000, 7000, 7000, 3000, 2000, 2000, 3000, 2000, 7000, 500, 3500, 5000, 7000],
    'days':      [23, 28, 18, 29, 18, 22, 28, 31, 24, 31, 9, 17, 28, 25, 24, 22]
}
df = pd.DataFrame(data)
df['days'] = df['salary'] / (df['food'] + df['transport'] + df['data'])
df['data'] = df['data'] / 7
with st.expander("See training data"):
    st.dataframe(df)

X = df[['salary', 'food', 'transport', 'data']]
y = df['days']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

mae = mean_absolute_error(y_test, model.predict(X_test))


model.fit(X, y)

mae = mean_absolute_error(y_test, model.predict(X_test))
st.write("MAE:", round(mae, 2), "days")


currency = st.selectbox("Currency", ["₦", "$", "£", "€", "KSh", "GH₵"])

salary = st.slider(f"Monthly Salary ({currency})", 30000, 200000, 100000, step=5000)
food = st.slider(f"Daily Food Spend ({currency})", 500, 5000, 500, step=100)
transport = st.slider(f"Transport Per Day ({currency})", 0, 3000, 3000, step=100)
data_per_week = st.slider(f"Data Per Week ({currency})", 500, 7000, 7000, step=500)

if st.button("Predict"):
    days = int(round(model.predict([[salary, food, transport, data_per_week / 7]])[0]))
    broke_date = date.today() + timedelta(days=days)
    st.success(f"✅You will be broke in {days} days")
    st.write("💀Broke date:", broke_date.strftime("%A, %d %B %Y"))