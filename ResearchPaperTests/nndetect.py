import cv2 as cv
import numpy as np
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from deepface import DeepFace as df
import multiprocessing as mp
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

model = YuNet(modelPath=r"C:\Users\ASUS\Downloads\face_detection_yunet_2023mar.onnx",inputSize=[640, 480])
#--------------------------------------------------------------------------------------------------------------------------------#|
#--------------------------------------------------------------------------------------------------------------------------------#
#--------------------------------------------------------------------------------------------------------------------------------#
#--------------------------------------------------------------------------------------------------------------------------------#

#My imports/ neccesary imports and functions
face_classifier = cv2.CascadeClassifier(r"D:\Fabio\FaceDetection\haarcascade_frontalface_default.xml")
def show(img,figsize=(20,10)):
    """ Takes an image array as a parameter and shows the image but bigger, useful in jupyter"""
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111)
    ax.imshow(img,cmap= 'gray')



def detect_face (img,scale=1.15,neighbor=3):
    """ Detect all the faces and return an image array that contain rectangle that encapsulate the faces

        Takes an image array as a parameter
    """
    face_img = img.copy()
    face_rect = face_classifier.detectMultiScale(face_img,1.15,neighbor)
    i = 0
    for (x,y,w,h) in face_rect:
        cv2.rectangle(face_img,(x,y),(x+w,y+h),(255,255,255),2)
        i+=1
    return face_img,i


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

face_classifier = cv2.CascadeClassifier(r"D:\Fabio\FaceDetection\haarcascade_frontalface_default.xml")
def fps(prev_frame_time,new_frame_time):
    """ Returns the frames per second of the camera"""
    new_frame_time = time.time() 
    fps = 1/(new_frame_time-prev_frame_time) 
    prev_frame_time = new_frame_time 
    return int(fps) , prev_frame_time , new_frame_time

def recog_face(img,db =r"D:\Fabio\FaceDetect\database"):
    return df.find(img,db,model_name="ArcFace")

def detect_inference(frame):
    faces = model.infer(frame)
    return faces
def clear_file(file):
    with open(file, "w") as f:
        pass

def pad_image_to_target(image, target_shape, pad_value=0):
    """
    Pads an image to match a target shape.

    Args:
        image: The input image as a NumPy array.
        target_shape: The desired shape (height, width) as a tuple.
        pad_value: The value to use for padding (default is 0).

    Returns:
        The padded image as a NumPy array.
    """
    height_diff = max(0, target_shape[0] - image.shape[0])
    width_diff = max(0, target_shape[1] - image.shape[1])

    top_pad = height_diff // 2
    bottom_pad = height_diff - top_pad
    left_pad = width_diff // 2
    right_pad = width_diff - left_pad

    
    padding = ((top_pad, bottom_pad), (left_pad, right_pad))

    if len(image.shape) == 3:
        padding += ((0, 0),)

    padded_image = np.pad(image, padding, mode='constant', constant_values=pad_value)

    return padded_image

def totaldetect(frames):
    amount = 0
    frame = frames.copy()
    face_rect = face_classifier.detectMultiScale(frame,1.15,minNeighbors=3)
    for (x,y,w,h) in face_rect:
        face_rect = face_classifier.detectMultiScale(frame,1.15,minNeighbors=3)
        frames = frame[y-5:y+h+5,x-5:x+w+5]
        h, w, _ = frames.shape
        model.setInputSize([w, h])
        results = model.infer(frames)
        xyy = visualize(frames,results)
        xyy = pad_image_to_target(xyy,(frame[y-5:y+h+5,x-5:x+w+5].shape[0],frame[y-5:y+h+5,x-5:x+w+5].shape[1]))
        if results.shape[0] != 0:
            frame[y-5:y+h+5,x-5:x+w+5] = xyy
        

        amount+=results.shape[0]

    return frame , amount

def ResizeWithAspectRatio(image, width=None, height=None, inter=cv2.INTER_AREA):
    dim = None
    (h, w) = image.shape[:2]

    if width is None and height is None:
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))

    return cv2.resize(image, dim, interpolation=inter)


    
import os
from os import listdir
folder_dir = r"C:\Users\ASUS\Downloads\imgsss"
for i, images in enumerate(os.listdir(folder_dir)):
    print(i+1)
    frame = cv2.imread(r"{}\{}".format(folder_dir,images))
    framess = totaldetect(frame)
    frames = detect_face(frame)
    if i ==0:
        newimg =ResizeWithAspectRatio(framess[0],386,736)
        newim =ResizeWithAspectRatio(frames[0],386,736)
    elif i ==1:
        newimg =ResizeWithAspectRatio(framess[0],720, 1280)
        newim =ResizeWithAspectRatio(frames[0],720, 1280)
    else:
        newimg =ResizeWithAspectRatio(framess[0],800, 403)
        newim =ResizeWithAspectRatio(frames[0],800, 403)
    cv2.imshow(f"dengan neural network {i+1}",newimg)
    cv2.imshow(f"tanpa neural network {i+1}",newim)
    print(f"dengan neural network ",framess[1])
    print(f"tanpa neural network ",frames[1])








while True:
    a = cv2.waitKey(1) & 0XFF
    if a == 27:
        cv2.destroyAllWindows()
        break