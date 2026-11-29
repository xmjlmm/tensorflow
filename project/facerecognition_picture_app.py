# -*- coding: utf-8 -*-
"""

@author: zzk
"""

import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, Conv2D, MaxPooling2D
from load_face_dataset import resize_image

#图片进行预测
def face_predict(model,image):
    # 将探测到的人脸reshape为符合输入要求的尺寸z
    image = resize_image(image)
    image = image.reshape((1, IMAGE_SIZE, IMAGE_SIZE, 3))
    # 图片浮点化并归一化
    image = image.astype('float32')
    image /= 255
    result = model.predict(image)

    return result.argmax(axis=-1)

IMAGE_SIZE = 64 # 指定图像大小

#输入模型的类型（64,64,3）图片大小是64*64,3通道
inputtype = (IMAGE_SIZE, IMAGE_SIZE, 3)

#搭建CNN网络，4层卷积神经网络，后面拉平后2层全连接网络
model = Sequential([
    Conv2D(filters=32,kernel_size=(3,3),padding='same',input_shape=inputtype),
    Activation('relu'),
    Conv2D(filters=32, kernel_size=(3, 3)),
    MaxPooling2D(pool_size = (2,2)),
    Conv2D(filters=64, kernel_size=(3, 3), padding = 'same'),
    Activation('relu'),
    Conv2D(filters=64, kernel_size=(3, 3)),
    Activation('relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.25),
    Dense(2, activation='softmax')
])

#加载模型参数
model.load_weights('./model/me.face.model.h5')
              
#框住人脸的矩形边框颜色       
# cv2.namedWindow('Detecting your face.') # 创建窗口
color = (0, 255, 0)
# 加载CV2的分类器
classifier = cv2.CascadeClassifier('haarcascade_frontalface_alt2.xml')
image_path = input("the path of test picture:")
print(image_path)
# zzk = cv2.imread('zzk.jpg')
zzk = cv2.imread(image_path)
gray = cv2.cvtColor(zzk, cv2.COLOR_BGR2GRAY)
#利用CV2发现人脸
faceRects=classifier.detectMultiScale(gray,scaleFactor=1.2,minNeighbors=3,minSize=(32,32))
if len(faceRects) > 0:
    for faceRect in faceRects:
        x, y, w, h = faceRect

        #截取脸部图像提交给模型识别这是谁
        image = zzk[y - 10: y + h + 10, x - 10: x + w + 10]
        # 可能人脸探测有问题，会报错 error
        if image is None:
            break
        else:
            faceID = face_predict(model, image)
#           #如果是“我”
            if faceID[0] == 0:
                cv2.rectangle(zzk, (x - 10, y - 10), (x + w + 10, y + h + 10), color, thickness = 2)
##--------------------------------------------Stduent Program-------------------------------------------------------##
#############################################根据提示进行编写程序###########################################################
#   LabName：                                 基于openCV和Keras的人脸识别实验
#   Task：   1.在if....else循环语句中完成对图片的文字提示，若符合则提示“zzk”，反之则提示“Unkonwn“。
#           2.文字提示坐标x,y均在原来的基础上增加30，字体设置为cv2.FONT_HERSHEY_SIMPLEX，字号为1，自己定义颜色，字的线宽为2.


########################################################################################################################
 ##------------------------------------------Student Programl End------------------------------------------------------##

cv2.imshow("Detecting your face.", zzk)
cv2.waitKey(0)
cv2.destroyAllWindows()
