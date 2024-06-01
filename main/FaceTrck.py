import cv2
import numpy as np
import time
from deepface import DeepFace as df
import multiprocessing as mp
import serial
from facetrackutils import *

#yunet model
model = YuNet(modelPath=r"main\allmodels\face_detection_yunet_2023mar.onnx",)

#haarcascade initiation
face_classifier = cv2.CascadeClassifier(r"main\allmodels\haarcascade_frontalface_default.xml")
    
#open serial port
ser = serial.Serial("COM3",9600)


#main code
timers = time.time() *1000
tracker = cv2.TrackerCSRT_create()
cap = cv2.VideoCapture(0)
time.sleep(1)

#read the camera a few times starting it
ret, frame = cap.read()
ret, frame = cap.read()
ret, frame = cap.read()
ret, frame = cap.read()
ret, frame = cap.read()
ret, frame = cap.read()
ret, frame = cap.read()

#countdown
print("starting in 3")
time.sleep(1)
print("starting in 2")
time.sleep(1)
ret, frame = cap.read()
print("starting in 1")
ret, frame = cap.read()
time.sleep(1)
print("starting!!!!!")

#get width and height
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame =cv2.flip(frame,0)

#getting the rectangle of the biggest face
ret, roi = first_rect(frame)
while True:
    if ret == True:
        #init the tracker using the frame and the biggest face
        try:
            tracker.init(frame,roi)
            print("working")
        except:
            print("idling")
            ret, frame = cap.read()
            cv2.imshow("frame",frame)
            cv2.waitKey(1)
            continue
        
        #start timer
        timer = time.time()
        #variable for failure
        fail = 0
        serialfail = 0
        error = False
        while True:

<<<<<<< Updated upstream
if ret == True:
    #init the tracker using the frame and the biggest face
    tracker.init(frame,roi)
    
    #start timer
    timer = time.time()
    #variable for failure
    fail = 0
    serialfail = 0
    
    while True:

        #capturing the frame from the camera
        ret, frame = cap.read()
        
        #flipping the frame
        frame =cv2.flip(frame,0)
        
        #mapping the the rectangle coordinate to a tuple
        (x,y,w,h) = tuple(map(int,roi))
        
        #reset the tracker every 5 second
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
            #if timer isnt over in 5 second just update it
            success, roi = tracker.update(frame)
        
        
        a = cv2.waitKey(1) & 0XFF
        
        #if button pressed is q reset the tracker manually
        if a == ord("q"):
            print("manual RESETTED")
            tracker = cv2.TrackerCSRT_create()
            ret, roi = first_rect(frame)
            try:
                ret = tracker.init(frame,roi)
=======
            #capturing the frame from the camera
            ret, frame = cap.read()
            
            #flipping the frame
            # frame =cv2.flip(frame,0)
            
            #mapping the the rectangle coordinate to a tuple
            (x,y,w,h) = tuple(map(int,roi))
            
            #reset the tracker every 5 second
            if time.time() >= (timer + 5):
                if error==False:
                    print("RESETTED")
                    error = True
                try:
                    ret, roi = first_rect(frame)
                    tracker = cv2.TrackerCSRT_create()
                    ret = tracker.init(frame,roi)
                    error = False
                except:
                    print("idles")
                    cv2.imshow("frame",frame)
                    cv2.waitKey(1)
                    continue
                timer = time.time()
            else:
                #if timer isnt over in 5 second just update it
>>>>>>> Stashed changes
                success, roi = tracker.update(frame)
            
            
            a = cv2.waitKey(1) & 0XFF
            
            #if button pressed is q reset the tracker manually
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
            
            #mapping the the rectangle coordinate to a tuple
            (x,y,w,h) = tuple(map(int,roi))
            
            #if updating the tracker is a success then continue with the main code
            if success == True:
                
                #put fps and a border on the persons face
                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,0),5) 
                cv2.putText(frame,"Face Detected X{}Y{}".format(x,y),(x,y-4),cv2.FONT_HERSHEY_SIMPLEX,0.35,(255,0,0),1)
                
                #find the forehead coordinate
                headx,heady = findforehead(((x,y,w,h)))

                #interpolate the coordinate to the servo
                
                #please configure this as my servo isnt rotating 180 degree but more than 200 degree
                headx = np.interp(headx,[0,width],[56,129]) -20
                heady = np.interp(heady,[0,height],[57,124]) -14
                
<<<<<<< Updated upstream
                #print servo coordinate
                print(cmd)
                cmd = cmd + "\r"
                try:
                    #write to the arduino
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
        #check again
        k = cv2.waitKey(1) & 0XFF
        if k == 27:
            break
        
        cv2.imshow("frame",frame)
        
else:
    print("please reset it")
    while True:
        ret, frame = cap.read()
        frame =cv2.flip(frame,0)
=======
                #if the coordinate is not negative or more than 180 send the data to the arduino
                if ((heady >= 0) and(heady <= 180)) and ((headx >= 0) and(headx <= 180)) and ((time.time()*1000) >= timers + 5):
                    #convert ms to seconds
                    timers = time.time() *1000
                    
                    #string to send to arduino
                    cmd = "X{}Y{}".format(headx,heady)
                    
                    #print servo coordinate
                    # print(cmd)
                    # cmd = cmd + "\r"
                    # try:
                    #     #write to the arduino
                    #     ser.write(cmd.encode())
                    # except:
                    #     print("fail at",cmd)
                    #     serialfail +=1
                    #     try:
                    #         if serialfail >= 5:
                    #             ser = serial.Serial("COM3",9600)
                    #             print("serial Reopened")
                    #     except:
                    #         serialfail -= 1
            #check again
            k = cv2.waitKey(1) & 0XFF
            if k == 27:
                break
            
            cv2.imshow("frame",frame)
            
    else:
        print("idle")
        ret, frame = cap.read()
        
>>>>>>> Stashed changes
        cv2.imshow("frame",frame)
        cv2.waitKey(1)
        
        ret, roi = first_rect(frame)
        continue
    

            
    if k ==27:
        break

cap.release()
cv2.destroyAllWindows()

#For March3 or this afternoon
""" find the length and height of the camera, and then divide it to fit it inside (45 -> 180) <----(by adding 45 and divide by 135) of y and 180 of x"""
#for monday find interpolation for y 