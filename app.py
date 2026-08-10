import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IPL Win Predictor", page_icon="🏏", layout="wide")

with open("model.pkl","rb") as f:
    model=pickle.load(f)

teams=["Chennai Super Kings","Mumbai Indians","Royal Challengers Bengaluru",
       "Kolkata Knight Riders","Rajasthan Royals","Sunrisers Hyderabad",
       "Delhi Capitals","Punjab Kings","Lucknow Super Giants","Gujarat Titans"]
venues=["Wankhede Stadium","M. Chinnaswamy Stadium","MA Chidambaram Stadium",
         "Eden Gardens","Narendra Modi Stadium","Rajiv Gandhi International Stadium"]

st.title("🏏 IPL Win Predictor")
st.caption("Machine Learning dashboard for T20 chase analysis")

c1,c2=st.columns(2)
with c1:
    batting=st.selectbox("Batting Team",teams)
    venue=st.selectbox("Venue",venues)
with c2:
    bowling=st.selectbox("Bowling Team",[t for t in teams if t!=batting])
    target=st.number_input("Target Score",100,300,185,1)

c1,c2,c3=st.columns(3)
with c1:
    current=st.number_input("Current Score",0,299,120,1)
with c2:
    overs=st.number_input("Overs Completed",0.1,19.5,15.0,0.1)
with c3:
    wickets=st.number_input("Wickets Lost",0,9,4,1)

balls_bowled=int(overs*6)
balls_bowled=min(balls_bowled,119)
runs_remaining=max(target-current,0)
balls_remaining=max(120-balls_bowled,0)
crr=current/overs if overs>0 else 0
rrr=(runs_remaining/(balls_remaining/6)) if balls_remaining>0 else 0

st.divider()
m1,m2,m3,m4=st.columns(4)
m1.metric("Current Run Rate",f"{crr:.2f}")
m2.metric("Required Run Rate",f"{rrr:.2f}")
m3.metric("Runs Remaining",f"{runs_remaining}")
m4.metric("Balls Remaining",f"{balls_remaining}")

if st.button("🔮 Predict Win Probability", use_container_width=True):
    features=pd.DataFrame([{
        "target":target,
        "current_score":current,
        "overs":overs,
        "wickets":wickets
    }])
    probs=model.predict_proba(features)[0]
    # Class 1 = chase success
    batting_prob=float(probs[list(model.classes_).index(1)]*100)
    bowling_prob=100-batting_prob

    st.subheader("📊 Win Prediction")
    st.progress(int(round(batting_prob)),text=f"{batting}: {batting_prob:.1f}%")
    st.progress(int(round(bowling_prob)),text=f"{bowling}: {bowling_prob:.1f}%")

    chart=pd.DataFrame({
        "Team":[batting,bowling],
        "Win Probability (%)":[batting_prob,bowling_prob]
    }).set_index("Team")
    st.bar_chart(chart)

    winner=batting if batting_prob>=50 else bowling
    st.success(f"Predicted winner: **{winner}**")

st.info("Demo project: the training data is synthetic and intended for learning/portfolio use. For a production-quality predictor, train on verified historical ball-by-ball IPL data.")
