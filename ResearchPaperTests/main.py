import cv2 as cv
import numpy as np
import os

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

model = YuNet(modelPath=r"C:\Users\ASUS\Downloads\face_detection_yunet_2023mar.onnx",inputSize=[640, 480])











import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from deepface import DeepFace as df
import multiprocessing as mp
#--------------------------------------------------------------------------------------------------------------------------------#|
#--------------------------------------------------------------------------------------------------------------------------------#
#--------------------------------------------------------------------------------------------------------------------------------#
#--------------------------------------------------------------------------------------------------------------------------------#

#My imports/ neccesary imports and functions

face_classifier = cv2.CascadeClassifier(r"haarcascade_frontalface_default.xml")
def show(img):
    """ Takes an image array as a parameter and shows the image but bigger, useful in jupyter"""
    fig = plt.figure(figsize=(20,10))
    ax = fig.add_subplot(111)
    ax.imshow(img,cmap= 'gray')



def detect_face (img,scale=1.15,neighbor=3):
    """ Detect all the faces and return an image array that contain rectangle that encapsulate the faces

        Takes an image array as a parameter
    """
    face_img = img.copy()
    face_rect = face_classifier.detectMultiScale(face_img,1.15,neighbor)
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

face_classifier = cv2.CascadeClassifier(r"D:\Fabio\FaceDetection\haarcascade_frontalface_default.xml")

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
#lets say x  = prev y = new 
# x = 0 y = 1


def fps(prev_frame_time,new_frame_time):
    """ Returns the frames per second of the camera"""
    new_frame_time = time.time() 
    fps = 1/(new_frame_time-prev_frame_time) 
    prev_frame_time = new_frame_time 
    return int(fps) , prev_frame_time , new_frame_time

#test the speed of inferencing a model + haarcascade  FPSTEST



detector = (r"D:\Fabio\public\ultra-lightweight-face-detection-rfb-320\ultra-lightweight-face-detection-rfb-320.onnx")
#with multiprocessing
cap = cv2.VideoCapture(0)

prev_frame_time = 0

new_frame_time = 0

fps_avg1 = []
timer = time.time()
print("start")
while True:
    ret, frame = cap.read()
    a = cv2.waitKey(1) & 0XFF
    p = mp.Process(target=(detect_inference), args=(frame,))
    q = mp.Process(target=(recog_face), args=(frame,))

    ret, frame = first_face(frame)
    fpw,prev_frame_time,new_frame_time= fps(prev_frame_time,new_frame_time)
    cv2.putText(frame,str(fpw),(10,20),fontFace=1,fontScale=1,color=(0,0,0),thickness=3)
    print("FPS:",fpw)
    
    fps_avg1.append(fpw)
    cv2.imshow("Multiprocess",frame)
    if (time.time() - timer) >= 10:
        break
    if a == 27:
        break
cap.release()
cv2.destroyAllWindows()


print("Without multiprocessing")
#without multiprocessing
cap = cv2.VideoCapture(0)
fps_avg2 = []
prev_frame_time = 0
# used to record the time at which we processed current frame 
new_frame_time = 0
cap = cv2.VideoCapture(0)
timer = time.time()
while True:
    ret, frame = cap.read()
    a = cv2.waitKey(1) & 0XFF
    detect_inference(frame)
    ret, frame = first_face(frame)
    
    fpw,prev_frame_time,new_frame_time= fps(prev_frame_time,new_frame_time)
    cv2.putText(frame,str(fpw),(10,20),fontFace=1,fontScale=1,color=(0,0,0),thickness=3)
    
    print("FPS:",fpw)
    fps_avg2.append(fpw)
    cv2.imshow("no_multiprocess",frame)
    if (time.time() - timer) >= 10:
        break
    if a == 27:
        break
cap.release()
cv2.destroyAllWindows()
from scipy.signal import savgol_filter
#plotting the results
fig1 = plt.figure(figsize=(20,10))
fps_av1 = savgol_filter(fps_avg1, window_length=8, polyorder=2)
fps_av2 = savgol_filter(fps_avg2, window_length=8, polyorder=2)
ax1 = fig1.add_axes([0,0,1,1]) # type: ignore
ax1.plot(fps_av1, label = "Dengan multiprocessing", color = "red")
ax1.plot(fps_av2, label = "Tanpa multiprocessing", color = "blue")
ax1.text(0,0,"Rata-Rata Fps Dengan Multiprocessing:{},         Rata-Rata Fps Tanpa Multiprocessing:{}".format((sum(fps_avg1)/ len(fps_avg1)) , (sum(fps_avg2) / len(fps_avg2))) )
ax1.legend()
plt.axis('on')

print()
print()
print("Fps Dengan Multiprocessing: {}".format(str(fps_avg1)))
print("Fps Tanpa Multiprocessing: {}".format(str(fps_avg2)))
print("Rata-Rata Fps Dengan Multiprocessing: {}".format(str(sum(fps_avg1)/ len(fps_avg1))))
print("Rata-Rata Fps Tanpa Multiprocessing: {}".format(str(sum(fps_avg2)/ len(fps_avg2))))

while True:
    cv2.imshow("frame",frame)
    plt.show()
    a = cv2.waitKey(1) & 0XFF
    if a == 27:
        break
cv2.destroyAllWindows()
with open(r"D:\Fabio\Test_Result\fpsMultiprocessing.txt","a") as f:
    f.write("Fps With Multiprocessing: {}".format(str(fps_avg1)))
    f.write("\n")
    f.write("Fps Without Multiprocessing: {}".format(str(fps_avg2)))
    f.write("\n")
    f.write("Average Fps With Multiprocessing: {}".format(str(sum(fps_avg1)/ len(fps_avg1))))
    f.write("\n")
    f.write("Average Fps Without Multiprocessing: {}".format(str(sum(fps_avg2)/ len(fps_avg2))))
    f.write("\n")

