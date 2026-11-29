# -*- coding: UTF-8 -*-

import tensorflow as tf
from sklearn import datasets
import numpy as np

#导入数据，x_train为特征值，y_train为标签
x_train = datasets.load_iris().data
y_train = datasets.load_iris().target

#随机打乱数据
np.random.seed(116)
np.random.shuffle(x_train)
np.random.seed(116)
np.random.shuffle(y_train)
tf.random.set_random_seed(116)

#描述网络结构，3个神经元(3分类)，softmax的激活函数，L2的正则化
model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(3, activation='softmax', kernel_regularizer=tf.keras.regularizers.l2())
])

#在compile中配置训练方法。采用SGD的优化器，学习率为0.1，y_即为y_train，为数字0,1,2，predict为独热码的概率分布，
#所以loss是sparse_categorical的交叉熵，acc是sparse_categorical
model.compile(optimizer=tf.keras.optimizers.SGD(lr=0.1),
              #loss='categorical_crossentropy',
              loss ='sparse_categorical_crossentropy',
              metrics=['sparse_categorical_accuracy'])
##--------------------------------------------Stduent Program-------------------------------------------------------##
#############################################根据提示进行编写程序###########################################################
#   LabName：                                 鸢尾花IRIS多分类全连接神经网络识别实验（Keras类实现）
#   Task：   1.在fit中执行训练过程，告知x_train和y_train是训练集，每个批次32个数值，数据集迭代500，从样本集划出20%做测试集





########################################################################################################################
##------------------------------------------Student Programl End------------------------------------------------------##

#打印网络的结构和参数统计
model.summary()

################## predict ######################
testdata = x_train[0]
#将输入数据变成2维数组，和模型的输入保持一致
x_predict = testdata[tf.newaxis, ...]
print("x_predict:", x_predict.shape)
result = model.predict(x_predict)
print(result)

pred = tf.argmax(result, axis=1)

#预测结果和正确结果是否相同
sess = tf.Session()
print('\n')
print(sess.run(pred))
print("y_train[0]:\n", y_train[0])

