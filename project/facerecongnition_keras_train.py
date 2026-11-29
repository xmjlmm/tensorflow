# -*- coding: utf-8 -*-
"""

@author: zzk
"""

import random
import tensorflow.keras as kr
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, Conv2D, MaxPooling2D
from load_face_dataset import load_dataset, resize_image, IMAGE_SIZE

#加载图片，并对图片进行预处理，生成训练的图片train_images和标签train_labels
#生成测试的图片test_images和标签test_labels
path_name ='dataset'
images, labels = load_dataset(path_name)
train_images, test_images, train_labels, test_labels = train_test_split(images, labels, test_size=0.3,random_state=random.randint(0, 100))
train_images = train_images.reshape(train_images.shape[0], IMAGE_SIZE, IMAGE_SIZE, 3)
test_images = test_images.reshape(test_images.shape[0], IMAGE_SIZE, IMAGE_SIZE, 3)
#输入模型的类型（64,64,3）图片大小是64*64,3通道
inputtype = (IMAGE_SIZE, IMAGE_SIZE, 3)
print(train_images.shape[0], 'train samples')
print(test_images.shape[0], 'test samples')
#对类别标签进行One-hot编码，模型中会使用categorical_crossentropy作为损失函数
train_labels = kr.utils.to_categorical(train_labels, 2)
test_labels = kr.utils.to_categorical(test_labels, 2)
# 图像归一化，将图像的各像素值归一化到0~1区间
train_images /= 255
test_images /= 255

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


#配置训练方法
model.compile(optimizer='adam',
              loss ='categorical_crossentropy',
              metrics=['accuracy'])

#数据增加处理
datagen = ImageDataGenerator(rotation_range = 20,
                             width_shift_range  = 0.2,
                             height_shift_range = 0.2,
                             horizontal_flip = True)

#在fit_generator中执行训练过程，分批次的导入数据，train_images训练图片，train_labels训练标签
model.fit_generator(datagen.flow(train_images, train_labels,batch_size=32),epochs=15)

#评估训练模型
# evaluate返回的结果是list，两个元素分别是test loss和test accuracy
score = model.evaluate(test_images, test_labels)
# 注意这里.3f后面的第二个百分号就是百分号，其余两个百分号则是格式化输出浮点数的语法。
print("%s: %.3f%%" % (model.metrics_names[1], score[1] * 100))

#保存训练参数
file_path = './model/me.face.model.h5'
model.save_weights(file_path)

