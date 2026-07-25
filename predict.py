import cv2
import mediapipe as mp
import joblib


# Load model
model = joblib.load("pose_model.pkl")
encoder = joblib.load("encoder.pkl")


# MediaPipe
mp_pose = mp.solutions.pose

pose = mp_pose.Pose()


# Webcam
cap = cv2.VideoCapture(0)


while True:

    ret, frame = cap.read()

    if not ret:
        break


    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    result = pose.process(rgb)


    if result.pose_landmarks:

        features=[]

        for lm in result.pose_landmarks.landmark:

            features.extend([
                lm.x,
                lm.y,
                lm.z,
                lm.visibility
            ])


        # Prediction
        prediction = model.predict(
            [features]
        )


        label = encoder.inverse_transform(
            prediction
        )[0]


        # Confidence
        probability = model.predict_proba(
            [features]
        )


        confidence = max(probability[0]) * 100



        text = f"{label} : {confidence:.2f}%"



        cv2.putText(
            frame,
            text,
            (50,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0,255,0),
            3
        )


    cv2.imshow(
        "Human Pose Detection",
        frame
    )


    # Press q to quit
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break



cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)