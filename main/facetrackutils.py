import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from deepface import DeepFace as df
import multiprocessing as mp
import serial



#haarcascade initiation
face_classifier = cv2.CascadeClassifier(r"main\allmodels\haarcascade_frontalface_default.xml")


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

        self._model = cv2.FaceDetectorYN.create(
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
        self._model = cv2.FaceDetectorYN.create(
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
#yunet extra function to visualize images
def visualize(image, results, box_color=(0, 255, 0), text_color=(0, 0, 255), fps=None):
    """ putting a border to all face detected to visualize the faces detected in the frame and also highlight any eyes, nose and mouth in the image
    
    Args:
        image (numpy int array): the image that is to have border of the faces
        results (numpy int array): results of the yunet infer method on an image
        box_color (tuple, optional):  The color of the box displayed must be a tuple in (R,G,B) ,Defaults to (0, 255, 0).
        text_color (tuple, optional): The color of the text displayed must be a tuple in (R,G,B) ,Defaults to (0, 0, 255).
        fps (boolean, optional): If None the fps will not be displayed else it will display the fps ,Defaults to None.

    Returns:
        matrix: the image after putting borders on the face
    """
    output = image.copy()
    landmark_color = [
        (255,   0,   0), # right eye
        (  0,   0, 255), # left eye
        (  0, 255,   0), # nose tip
        (255,   0, 255), # right mouth corner
        (  0, 255, 255)  # left mouth corner
    ]
    if fps is not None:
        cv2.putText(output, 'FPS: {:.2f}'.format(fps), (0, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color)

    for det in results:
        bbox = det[0:4].astype(np.int32)
        cv2.rectangle(output, (bbox[0], bbox[1]), (bbox[0]+bbox[2], bbox[1]+bbox[3]), box_color, 2)

        conf = det[-1]
        cv2.putText(output, '{:.4f}'.format(conf), (bbox[0], bbox[1]+12), cv2.FONT_HERSHEY_DUPLEX, 0.5, text_color)

        landmarks = det[4:14].astype(np.int32).reshape((5,2))
        for idx, landmark in enumerate(landmarks):
            cv2.circle(output, landmark, 2, landmark_color[idx], 2)
    return output




model = YuNet(modelPath=r"main\allmodels\face_detection_yunet_2023mar.onnx",)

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
        h, w, _ = img[y:y+h,x:x+w].shape
        model.setInputSize([w, h])
        score = model.infer(img[y:y+h,x:x+w])
        if score.shape[0] != 0:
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
        h, w, _ = img[y:y+h,x:x+w].shape
        model.setInputSize([w, h])
        score = model.infer(img[y:y+h,x:x+w])
        if score.shape[0] != 0:
            area = w * h
            
            if area >= v:
                xa,ya,wa,ha = x,y,w,h
                v = area
                
                cv2.rectangle(face_img,(xa,ya),(xa+wa,ya+ha),(255,255,255),2)
        else:
            continue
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
        h, w, _ = img[y:y+h,x:x+w].shape
        model.setInputSize([w, h])
        score = model.infer(img[y:y+h,x:x+w])
        if score.shape[0] != 0:
            if area >= v:
                xa,ya,wa,ha = x,y,w,h
                v = area
        else:
            continue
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

def recog(frame, coordinates, database):
    """identify the person in the image
    Args:
        frame (array): the image which is to be recognize
        coordinates (tuple): The coordinate of the face which consist of (x,y,w,h)
        database (path): a path to a folder which consist of the database of photos
    Returns:
        array: the image
    """
    ret = False
    x, y, w, h = coordinates  # Corrected tuple unpacking
    dframe = (np.array(df.find(frame[y:y+h,x:x+w], database, "ArcFace", enforce_detection=True, silent=True))).tolist()
    imgpath = dframe[0][0][0]  # Direct access to the element
    if imgpath is not None:
        ret = True
        name = imgpath.split("\\")[-1].split(".jpeg")[0]  # Optimized string operations
    return ret, name
