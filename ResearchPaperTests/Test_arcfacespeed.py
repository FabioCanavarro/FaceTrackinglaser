# ArcSpeedTest
from matplotlib import axes
import numpy as np
import cv2
import time
from deepface import DeepFace as df
import os
witharray = []
withoutarray = []
tries = 100    
db = r"D:\Fabio\Test_Result\database"
target = r"D:\Fabio\Test_Result\arcface_speed"
cascade = cv2.CascadeClassifier(r"D:\FaceDetect\haarcascade_frontalface_default.xml")
time.sleep(1)
def recog(frame, database,detector = "opencv"):
    """identify the person in the image
    Args:
        frame (array): the image which is to be recognize
        coordinates (tuple): The coordinate of the face which consist of (x,y,w,h)
        database (path): a path to a folder which consist of the database of photos
    Returns:
        array: the image
    """
    ret = False
    dframe = (np.array(df.find(frame, database, "ArcFace", enforce_detection=True, silent=True, detector_backend= detector))).tolist()
    imgpath = dframe[0][0][0]  # Direct access to the element
    if imgpath is not None:
        ret = True
        name = imgpath.split("\\")[-1].split(".jpeg")[0]  # Optimized string operations
    return ret, name

def do():
    timer =time.time()
    d = 0
    try:
        d =recog(img,db,detector="skip")[1]
    except:
        pass
    do = time.time()-timer
    return d, do

def dotest():
    timer =time.time()
    d = []
    for img in newface:
        try:
            d.append(recog(img,db,detector="skip")[1])
        except:
            pass
    do = time.time()-timer
    return d, do

def test_without(individual = False):
    # with open(r"D:\Fabio\Test_Result\speedarcface.txt","a") as f:
    #     f.write("Without haarcascade")
    #     f.write("\n")
    global withoutarray
    for i in range(0,tries):
        d, timer = do()
        
        acc[0] = d
        acc[1] += timer
        withoutarray.append(acc[1])
        if individual == True:
            print("Number:",i+1,"Distance:",d,"Time:",timer)
        if i % 25 == 0:
            print("time:",acc[1]/(i+1))
            print("index",i,"total time", acc[1])
            print()
    #         with open(r"D:\Fabio\Test_Result\speedarcface.txt","a") as f:
    #             f.write("\n")
    #             f.write("Average:{}   time:".format(acc[0],acc[1]/(i+1)))
    #             f.write("index:{}   total time{}".format(i,acc[1]))
    #             f.write("\n")
    # with open(r"D:\Fabio\Test_Result\speedarcface.txt","a") as f:
    #     f.write("\n")
    #     f.write("total 1000 time: {}".format( acc[1]))
    #     f.write("\n")
    print()
    print()
    print(f"total {tries} time", acc[1])
    print()
    print()

    
def test_with(individual = False):
    # with open(r"D:\Fabio\Test_Result\speedarcface.txt","a") as f:
    #     f.write("With haarcascade")
    #     f.write("\n")
    for i in range(0,tries):
        d, timer = dotest()
        acc[0] = d
        acc[1] += timer
        witharray.append(acc[1])
        if individual == True:
            print("Number:",i+1,"Distance:",d,"Time:",timer)
        if i % 25 == 0:
            print("time:",acc[1]/(i+1))
            print("index",i,"total time", acc[1])
            print()
    #         with open(r"D:\Fabio\Test_Result\speedarcface.txt","a") as f:
    #             f.write("\n")
    #             f.write("Average:{}   time:".format(acc[0],acc[1]/(i+1)))
    #             f.write("index:{}   total time{}".format(i,acc[1]))
    #             f.write("\n")
    # with open(r"D:\Fabio\Test_Result\speedarcface.txt","a") as f:
    #     f.write("\n")
    #     f.write("total 1000 time:{}".format( acc[1]))
    #     f.write("\n")
    print()
    print()
    print(f"total {tries} time", acc[1])
    print()
    print()



inde = 0
for images in os.listdir(target):
    inde+=1
    if (images.endswith(".png")) or (images.endswith(".jpg")):
        
        acc = [0,0]
        img = cv2.imread(r"{}\{}".format(target,images))
        cv2.imshow("frame {}".format(inde),img)
        cv2.waitKey(2)
        newimg = cascade.detectMultiScale(img, 1.1, 4)
        newface = []
        for (x,y,w,h) in newimg:
            newface.append(img[y:y+h,x:x+w])
        
        print("Without haarcascade")
        test_without()

        print()
        print() 
        acc= [0,0]
        print("With haarcascade")

        test_with()
    break
import time
cv2.destroyAllWindows()
    #rule of thumb: the closer to 0 the more simillar the faces are
import matplotlib.pyplot as plt


plt.title("Frekuensi kumulatif kecepatan ArcFace")
plt.plot(range(len(withoutarray)),withoutarray,label="Tanpa haarcascade", color="red", linestyle="--")
plt.plot(range(len(witharray)),witharray, label="Dengan haarcascade", color="blue", linestyle="--")
plt.xlabel('Percobaan')
plt.ylabel('waktu')
plt.grid()
plt.legend()

plt.show()
