import cv2 as cv
import numpy as np


import numpy as np
import cv2 as cv

class YuNet:
    def __init__(self, modelPath, inputSize=[320, 320], confThreshold=0.6, nmsThreshold=0.3, topK=5000, backendId=0, targetId=0):
        self._modelPath = modelPath
        self._inputSize = tuple(inputSize) # [w, h]
        self._confThreshold = confThreshold
        self._nmsThreshold = nmsThreshold
        self._topK = topK
        self._backendId = backendId
        self._targetId = targetId

        self._model = cv.FaceDetectorYN.create(
            model=self._modelPath,
            config="",
            input_size=self._inputSize,
            score_threshold=self._confThreshold,
            nms_threshold=self._nmsThreshold,
            top_k=self._topK,
            backend_id=self._backendId,
            target_id=self._targetId)

    @property
    def name(self):
        return self.__class__.__name__

    def setBackendAndTarget(self, backendId, targetId):
        self._backendId = backendId
        self._targetId = targetId
        self._model = cv.FaceDetectorYN.create(
            model=self._modelPath,
            config="",
            input_size=self._inputSize,
            score_threshold=self._confThreshold,
            nms_threshold=self._nmsThreshold,
            top_k=self._topK,
            backend_id=self._backendId,
            target_id=self._targetId)

    def setInputSize(self, input_size):
        self._model.setInputSize(tuple(input_size))

    def infer(self, image):
        # Forward
        faces = self._model.detect(image)
        return np.array([]) if faces[1] is None else faces[1]
import time

def visualize(image, results, box_color=(0, 255, 0), text_color=(0, 0, 255), fps=None):
    output = image.copy()
    landmark_color = [
        (255,   0,   0), # right eye
        (  0,   0, 255), # left eye
        (  0, 255,   0), # nose tip
        (255,   0, 255), # right mouth corner
        (  0, 255, 255)  # left mouth corner
    ]
    if fps is not None:
        cv.putText(output, 'FPS: {:.2f}'.format(fps), (0, 15), cv.FONT_HERSHEY_SIMPLEX, 0.5, text_color)

    for det in results:
        bbox = det[0:4].astype(np.int32)
        cv.rectangle(output, (bbox[0], bbox[1]), (bbox[0]+bbox[2], bbox[1]+bbox[3]), box_color, 2)

        conf = det[-1]
        cv.putText(output, '{:.4f}'.format(conf), (bbox[0], bbox[1]+12), cv.FONT_HERSHEY_DUPLEX, 0.5, text_color)

        landmarks = det[4:14].astype(np.int32).reshape((5,2))
        for idx, landmark in enumerate(landmarks):
            cv.circle(output, landmark, 2, landmark_color[idx], 2)
    return output

model = YuNet(modelPath=r"C:\Users\ASUS\Downloads\face_detection_yunet_2023mar.onnx",)



import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from deepface import DeepFace as df
import multiprocessing as mp
from openvino.runtime import Core
#--------------------------------------------------------------------------------------------------------------------------------#|
#--------------------------------------------------------------------------------------------------------------------------------#
#--------------------------------------------------------------------------------------------------------------------------------#
#--------------------------------------------------------------------------------------------------------------------------------#

#My imports/ neccesary imports and functions
%matplotlib inline
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import serial
import time
import numpy as np
ser = serial.Serial("COM3",9600)#open serial port
def show(img):
    """ Takes an image array as a parameter and shows the image but bigger, useful in jupyter"""
    fig = plt.figure(figsize=(20,10))
    ax = fig.add_subplot(111)
    ax.imshow(img,cmap= 'gray')

face_classifier = cv2.CascadeClassifier(r"D:\fabio\FaceDetection\lbpcascade_frontalface.xml")

def detect_face (img):
    """ Detect all the faces and return an image array that contain rectangle that encapsulate the faces

        Takes an image array as a parameter
    """
    face_img = img.copy()
    face_rect = face_classifier.detectMultiScale(face_img,1.15,3)
    for (x,y,w,h) in face_rect:
        cv2.rectangle(face_img,(x,y),(x+w,y+h),(255,255,255),2)
    return face_img


def first_face(img):
    """ Detect the biggest faces and return an image array that contain rectangle that encapsulate the faces
    and ret which return true if it works and false if it doesnt

        Takes an image array as a parameter
    """
    face_img = img.copy()
    face_rect = face_classifier.detectMultiScale(face_img,1.15,3)
    v = 0
    xa,ya,wa,ha = 0,0,0,0
    for (x,y,w,h) in face_rect:
        area = w * h
        if area >= v:
            xa,ya,wa,ha = x,y,w,h
            v = area
            cv2.rectangle(face_img,(xa,ya),(xa+wa,ya+ha),(255,255,255),2)
    if v == 0:
        ret = False
    elif v != 0:
        ret = True
    return ret, face_img

def first_rect(img):
    """ Detect the biggest faces and return an set of coordinate pairs to make a rectangle that encapsulate the faces
    and ret which return true if it works and false if it doesnt

        Takes an image array as a parameter
    """
    face_img = img.copy()
    face_rect = face_classifier.detectMultiScale(face_img,1.15,3)
    v = 0
    xa,ya,wa,ha = 0,0,0,0
    for (x,y,w,h) in face_rect:
        area = w * h
        if area >= v:
            xa,ya,wa,ha = x,y,w,h
            v = area
    if v == 0:
        ret = False
    elif v != 0:
        ret = True
    return ret, (xa,ya,wa,ha)

face_classifier = cv2.CascadeClassifier(r"C:\Users\LENOVO\computer_vision\Computer-Vision-with-Python\DATA\haarcascades\haarcascade_frontalface_default.xml")

def findforehead(rect):
    x,y,w,h = rect
    #calc
    xhead = x + (w/2)
    yhead = y + (h/2)
    # the yhead is just unsure, i will try to input diffrent variable to divide h with
    return (xhead,yhead)
    













import time
timers = time.time() *1000
tracker = cv2.TrackerCSRT_create()
cap = cv2.VideoCapture(1)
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