import cv2
import mediapipe as mp
import numpy as np 
import json
import math
import csv
from engine import MLP
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 600)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 500)
with open('params_63-16-3_lr0.1_decay0.995_seed0_400steps.json','r') as f:
    weights=json.load(f)
model=MLP(63,[16,3],'relu')
params=model.parameters()
assert len(params)==len(weights)
for i , p in enumerate(params) :
    p.data=weights[i]
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
raw=[]
while True:
    success, frame = cap.read()
    if not success:
        break
    RGB_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(RGB_frame)
    key = cv2.waitKey(1) & 0xFF

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            wrist = handLms.landmark[mp_hands.HandLandmark.WRIST]
            index_mcp = handLms.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
            
            dist = np.linalg.norm(np.array([index_mcp.x, index_mcp.y]) - np.array([wrist.x, wrist.y]))
            if dist == 0: 
                dist = 0.001
            hand_features = []
            for id, lm in enumerate(handLms.landmark):
                lm_x = float((lm.x - wrist.x) / dist)
                lm_y = float((lm.y - wrist.y) / dist)
                lm_z = float((lm.z - wrist.z) / dist)
                
                hand_features.append([lm_x, lm_y, lm_z])
            hand_features_flat = [coord for point in hand_features for coord in point]
            outputs = [lg.data for lg in model(hand_features_flat)]
            predicted_class = outputs.index(max(outputs))
            m = max(outputs)
            e = [math.exp(v - m) for v in outputs]
            p = [ei / sum(e) for ei in e]
            confidence = p[predicted_class]
            cv2.putText(frame, f'Class: {predicted_class} ({confidence:.2f})', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if key in (ord('0'), ord('1'), ord('2')):
                label = int(chr(key))
                with open('test_camera.csv', 'a', newline='') as f:
                    writer = csv.writer(f)
                    if f.tell() == 0:
                        header = [f'{c}{i}' for i in range(1, 22) for c in 'xyz'] + ['label']
                        writer.writerow(header)
                    writer.writerow(hand_features_flat + [label])
    cv2.imshow("Frame", frame)
    
    if key == ord('q'):
        break

cv2.destroyAllWindows()
cap.release()
