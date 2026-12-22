import streamlit as st
from datetime import date, timedelta
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

st.title("🚧 Broke Forecast: Salary Survival Predictor")
st.caption("Forecasting how many days your salary will last")

# X = [salary, daily_spend, transport_per_day, data_per_week]
# y = days until broke
X = [
    [100000, 3000, 1000, 2000], [100000, 5000, 1500, 3000],
    [150000, 3000, 1000, 2000], [150000, 7000, 2000, 5000],
    [200000, 4000, 1000, 2000], [200000, 8000, 2500, 5000],
    [80000, 2000, 800, 1000], [80000, 4000, 1500, 3000],
    [300000, 5000, 1500, 3000], [300000, 10000, 3000, 7000],
    [120000, 2500, 1000, 1500], [120000, 6000, 2000, 4000],
    [50000, 1500, 500, 1000], [50000, 3000, 1000, 2000],
    [250000, 4500, 1200, 2500], [250000, 9000, 2800, 6000]
]
y = [21, 12, 30, 14, 30, 16, 22, 11, 30, 18, 28, 13, 20, 10, 30, 17]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
st.metric("MAE (Average Error)", f"{mae:.1f} days")

salary = st.slider("Monthly salary (₦)", 50000, 300000, 100000, step=10000)
daily_spend = st.slider("Daily spend on food etc (₦)", 1500, 10000, 3000, step=500)
transport = st.slider("Transport per day (₦)", 500, 3000, 1000, step=100)
data = st.slider("Data per week (₦)", 1000, 7000, 2000, step=500)

if st.button("Forecast"):
    result = model.predict([[salary, daily_spend, transport, data]])[0]
    result = int(round(result))
    
    broke_date = date.today() + timedelta(days=result)
    
    if result >= 25:
        st.success(f"✅ Your salary will last about {result} days. You are safe!")
    elif result >= 15:
        st.warning(f"⚠️ Your salary will last about {result} days. Spend wisely!")
    else:
        st.error(f"💀 Broke in about {result} days. You are COOKED!!!")
    
    st.write(f"📅 You will be broke by **{broke_date.strftime('%A, %d %B %Y')}**")