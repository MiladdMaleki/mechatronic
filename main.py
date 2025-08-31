import cv2,\
       mediapipe as mp,\
       time,\
       csv,\
       os

from collections import deque

import numpy as np
import tensorflow as tf

width , height = 640 , 480
cap = cv2.VideoCapture(0)
cap.set(3 , width)
cap.set(4 , height)
mediapipeHands = mp.solutions.hands
hands = mediapipeHands.Hands(max_num_hands=1)
Draw = mp.solutions.drawing_utils

model = tf.keras.models.load_model("gesture_lstm.keras")

dq = []
ans=-1
while True:

    _ , frame = cap.read()
    frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frameRGB)
    if  results.multi_hand_landmarks:
        for handlandmarks in results.multi_hand_landmarks:
            Draw.draw_landmarks(frame,handlandmarks,mediapipeHands.HAND_CONNECTIONS)
    

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            l=[]
            for pos in hand_landmarks.landmark:
                    l+=[pos.x,pos.y] 
        
        dq.append(l)
        if(len(dq)==30):
            #print(list(dq))
            sample = np.array(dq, dtype="float32")   # (30,42)
            sample = np.expand_dims(sample, axis=0)  # (1,30,42)
            pred_probs = model.predict(sample)
            pred_class = np.argmax(pred_probs, axis=1)[0]
            max_prob = pred_probs.max()          # بیشترین احتمال
            if max_prob > 0.7:
               ans=pred_class
               dq.clear()
    if ans!=-1:
      print(ans)
      ans=-1
    cv2.imshow('Webcam' , frame)
    key=cv2.waitKey(1) & 0xff       
    if key==ord('q'):
        break
                
cap.release()
cv2.destroyAllWindows()


