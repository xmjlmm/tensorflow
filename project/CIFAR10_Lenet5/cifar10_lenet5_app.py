import tensorflow as tf
import os
import numpy as np
from matplotlib import pyplot as plt
from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, MaxPool2D, Dropout, Flatten, Dense
from tensorflow.keras import Model
from PIL import Image

IMAGE_SIZE =32
#用class类搭建LeNet5卷积神经网络，利用卷积核提取特征，送入全连接网络
#2个卷积和2个池化，提取特征后输入全连接网络
class LeNet5(Model):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.c1 = Conv2D(filters=6, kernel_size=(5, 5),
                         activation='sigmoid')
        self.p1 = MaxPool2D(pool_size=(2, 2), strides=2)

        self.c2 = Conv2D(filters=16, kernel_size=(5, 5),
                         activation='sigmoid')
        self.p2 = MaxPool2D(pool_size=(2, 2), strides=2)

        self.flatten = Flatten()
        self.f1 = Dense(120, activation='sigmoid')
        self.f2 = Dense(84, activation='sigmoid')
        self.f3 = Dense(10, activation='softmax')

    def call(self, x):
        x = self.c1(x)
        x = self.p1(x)

        x = self.c2(x)
        x = self.p2(x)

        x = self.flatten(x)
        x = self.f1(x)
        x = self.f2(x)
        y = self.f3(x)
        return y

#建立网络模型
model = LeNet5()

#加载参数
model_save_path = "./checkpoint/LeNet5.ckpt"
model.load_weights(model_save_path)
##--------------------------------------------Stduent Program-------------------------------------------------------##
#############################################根据提示进行编写程序###########################################################
#   LabName：                                 CIFAR-10数据集彩色图片识别实验
#   Task：   1.读取需要检测的图片信息，一般同级目录下下可以直接读取，本次程序就是直接读取同级目录下的文件，然后将读取的文件输入进去，
#           再输入图片之前，需要将图片的格式首先进行转化，格式主要是32*32大小的尺寸。




########################################################################################################################
##------------------------------------------Student Programl End------------------------------------------------------##
#代码裁剪的图片，效果更加好


print(img_arr.shape)
plt.imshow(img_arr)  # 绘制图片
plt.show()

img_arr = img_arr/255
x_predict = img_arr[tf.newaxis, ...]
print("x_predict:", x_predict.shape)
result = model.predict(x_predict)
print(result)

pred = tf.argmax(result, axis=1)

sess = tf.Session()
print('\n')
print(sess.run(pred))






