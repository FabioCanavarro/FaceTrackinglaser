import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from deepface import DeepFace as df
import multiprocessing as mp
from openvino.runtime import Core
import serial
import cv2 as cv
from main.facetrackutils import *

#yunet model
model = YuNet(modelPath=r"C:\Users\ASUS\Downloads\face_detection_yunet_2023mar.onnx",)

#haarcascade initiation
face_classifier = cv2.CascadeClassifier(r"haarcascade_frontalface_default.xml")\
    
#open serial port
ser = serial.Serial("COM3",9600)


#main code
timers = time.time() *1000
tracker = cv2.TrackerCSRT_create()
cap = cv2.VideoCapture(0)
time.sleep(1)
ret, frame = cap.read()
ret, frame = cap.read()
ret, frame = cap.read()
ret, frame = cap.read()
ret, frame = cap.read()
ret, frame = cap.read()
ret, frame = cap.read()
print("2")
time.sleep(1)
ret, frame = cap.read()
print(1)
ret, frame = cap.read()
time.sleep(1)
print("dd")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(height)
print(width)
frame =cv2.flip(frame,0)


ret, roi = first_rect(frame)
if ret == True:
    tracker.init(frame,roi)
    timer = time.time()
    fail = 0
    serialfail = 0
    while True:

        ret, frame = cap.read()
        frame =cv2.flip(frame,0)
        (x,y,w,h) = tuple(map(int,roi))
        if time.time() >= (timer + 5):
            print("RESETTED")
            ret, roi = first_rect(frame)
            tracker = cv2.TrackerCSRT_create()
            try:
                ret = tracker.init(frame,roi)
            except:
                cv2.imshow("frame",frame)
                continue
            timer = time.time()
        else:
            success, roi = tracker.update(frame)
        a = cv2.waitKey(1) & 0XFF
        if a == ord("q"):
            print("manual RESETTED")
            tracker = cv2.TrackerCSRT_create()
            ret, roi = first_rect(frame)
            try:
                ret = tracker.init(frame,roi)
                success, roi = tracker.update(frame)
            except:
                print("manual reset error")
                fail += 1
                if fail >= 50:
                    break
        (x,y,w,h) = tuple(map(int,roi))
        if success == True:
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,0),5) 
            cv2.putText(frame,"Face Detected X{}Y{}".format(x,y),(x,y-4),cv2.FONT_HERSHEY_SIMPLEX,0.35,(255,0,0),1)
            headx,heady = findforehead(((x,y,w,h)))

            
            headx = np.interp(headx,[0,width],[56,129]) -20
            heady = np.interp(heady,[0,height],[57,124]) -14
            
            if ((heady >= 0) and(heady <= 180)) and ((headx >= 0) and(headx <= 180)) and ((time.time()*1000) >= timers + 5):
                timers = time.time() *1000
                cmd = "X{}Y{}".format(headx,heady)
                print(cmd)
                cmd = cmd + "\r"
                try:
                    ser.write(cmd.encode())
                except:
                    print("fail at",cmd)
                    serialfail +=1
                    try:
                        if serialfail >= 5:
                            ser = serial.Serial("COM3",9600)
                            print("serial Reopened")
                    except:
                        serialfail -= 1
        k = cv2.waitKey(1) & 0XFF
        if k == 27:
            break
        
        cv2.imshow("frame",frame)

        k = cv2.waitKey(1) & 0XFF
        if k == 27:
            break
else:
    print("please reset it")
    while True:
        ret, frame = cap.read()
        frame =cv2.flip(frame,0)
        cv2.imshow("frame",frame)


        k = cv2.waitKey(1) & 0XFF
        if k == 27:
            break

cap.release()
cv2.destroyAllWindows()

#For March3 or this afternoon
""" find the length and height of the camera, and then divide it to fit it inside (45 -> 180) <----(by adding 45 and divide by 135) of y and 180 of x"""
#for monday find interpolation for y 