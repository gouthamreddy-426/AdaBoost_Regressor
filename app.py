import streamlit as st
import pickle
import numpy as np

# Page Config
st.set_page_config(
    page_title="Creator Revenue Forecaster",
    page_icon="🎥",
    layout="centered"
)

# Load Model
model = pickle.load(
    open("models/adaboost_model.pkl", "rb")
)

scaler = pickle.load(
    open("models/scaler.pkl", "rb")
)

# CSS
st.markdown("""
<style>

.stApp{
background:linear-gradient(
135deg,
#0f172a,
#1e293b,
#334155
);
}

.title{
text-align:center;
font-size:42px;
font-weight:bold;
color:#38bdf8;
}

.subtitle{
text-align:center;
font-size:18px;
color:#cbd5e1;
margin-bottom:20px;
}

.prediction{
background:linear-gradient(
135deg,
#10b981,
#22c55e
);
padding:20px;
border-radius:15px;
text-align:center;
font-size:28px;
font-weight:bold;
color:white;
margin-top:20px;
}

.stButton>button{
width:100%;
height:3em;
border-radius:10px;
background:#2563eb;
color:white;
font-size:18px;
font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# Title

st.markdown(
'<div class="title">Creator Revenue Forecaster</div>',
unsafe_allow_html=True
)

st.markdown(
'<div class="subtitle">Estimate monthly creator earnings using AdaBoost Regression</div>',
unsafe_allow_html=True
)

# Inputs

subs = st.number_input(
"Subscribers",
100,
500000,
10000
)

views = st.number_input(
"Monthly Views",
1000,
5000000,
50000
)

engagement = st.slider(
"Engagement Rate (%)",
1.0,
15.0,
5.0
)

uploads = st.slider(
"Uploads Per Month",
1,
60,
10
)

experience = st.slider(
"Experience (Years)",
1,
20,
3
)

# Prediction

if st.button("Forecast Revenue"):

    data = np.array(
        [[
            subs,
            views,
            engagement,
            uploads,
            experience
        ]]
    )

    scaled = scaler.transform(data)

    prediction = model.predict(scaled)

    st.markdown(
        f"""
        <div class='prediction'>
        Estimated Monthly Revenue<br>
        $ {prediction[0]:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )