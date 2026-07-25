import cv2
import mediapipe as mp
import numpy as np
import os
import pandas as pd


mp_pose = mp.solutions.pose

pose = mp_pose.Pose()


def extract_landmarks(image):

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    result = pose.process(image_rgb)

    if result.pose_landmarks:

        features=[]

        for lm in result.pose_landmarks.landmark:

            features.extend([
                lm.x,
                lm.y,
                lm.z,
                lm.visibility
            ])

        return features

    return None



data=[]


for label in ["standing","sitting"]:

    path="HumanPoseDataset/"+label

    for img in os.listdir(path):

        image=cv2.imread(
            path+"/"+img
        )

        features=extract_landmarks(image)

        if features:

            features.append(label)

            data.append(features)



columns=[]

for i in range(132):
    columns.append("f"+str(i))

columns.append("label")


df=pd.DataFrame(
    data,
    columns=columns
)


df.to_csv(
    "pose_data.csv",
    index=False
)


print(df.head())