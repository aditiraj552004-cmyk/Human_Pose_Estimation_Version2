import streamlit as st
import cv2
import mediapipe as mp
import joblib
import numpy as np
import time
from collections import deque


# ---------------------------
# Load Model
# ---------------------------

model = joblib.load("pose_model.pkl")
encoder = joblib.load("encoder.pkl")


# ---------------------------
# MediaPipe
# ---------------------------

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


pose = mp_pose.Pose(
    min_detection_confidence=0.5
)


# ---------------------------
# Streamlit UI
# ---------------------------

st.set_page_config(
    page_title="Human Pose Detection",
    layout="wide"
)


st.title("🧍 Human Pose Detection Dashboard")



col1,col2 = st.columns(2)



with col1:

    st.subheader("Camera Feed")

    FRAME_WINDOW = st.image([])



with col2:

    st.subheader("Prediction")

    pose_text = st.empty()

    confidence_text = st.empty()

    time_text = st.empty()



# History
history = deque(maxlen=50)



# Timer
start_time=time.time()



# Camera

cap=cv2.VideoCapture(0)



while True:


    ret,frame=cap.read()

    if not ret:
        break



    rgb=cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    result=pose.process(rgb)



    label="No Person"
    confidence=0



    if result.pose_landmarks:


        features=[]


        for lm in result.pose_landmarks.landmark:

            features.extend([
                lm.x,
                lm.y,
                lm.z,
                lm.visibility
            ])



        prediction=model.predict(
            [features]
        )


        label=encoder.inverse_transform(
            prediction
        )[0]



        prob=model.predict_proba(
            [features]
        )


        confidence=max(prob[0])*100



        # Draw Skeleton

        mp_draw.draw_landmarks(
            frame,
            result.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )



    # Update dashboard

    pose_text.metric(
        "Current Pose",
        label
    )


    confidence_text.metric(
        "Confidence",
        f"{confidence:.2f}%"
    )


    elapsed=time.time()-start_time


    time_text.metric(
        "Running Time",
        f"{elapsed:.1f} sec"
    )



    history.append(label)



    FRAME_WINDOW.image(
        frame,
        channels="BGR"
    )



cap.release()