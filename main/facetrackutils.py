import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from deepface import DeepFace as df
import multiprocessing as mp
from openvino.runtime import Core
import serial
import cv2 as cv


#yunet model
model = YuNet(modelPath=r"C:\Users\ASUS\Downloads\face_detection_yunet_2023mar.onnx",)

#haarcascade initiation
face_classifier = cv2.CascadeClassifier(r"haarcascade_frontalface_default.xml")

#yunet class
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


#functions
def show(img):
    """ Takes an image array as a parameter and shows the image but bigger, useful in jupyter"""
    fig = plt.figure(figsize=(20,10))
    ax = fig.add_subplot(111)
    ax.imshow(img,cmap= 'gray')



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

def findforehead(rect):
    x,y,w,h = rect
    #calc
    xhead = x + (w/2)
    yhead = y + (h/2)
    # the yhead is just unsure, i will try to input diffrent variable to divide h with
    return (xhead,yhead)