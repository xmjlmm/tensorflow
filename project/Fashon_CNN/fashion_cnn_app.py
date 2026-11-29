from PIL import Image
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, MaxPool2D, Dropout, Flatten, Dense
from tensorflow.keras import Model

#设置10分类
type = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

#复现前向传播模型
model_save_path = "./checkpoint/LeNet5.ckpt"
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


model = LeNet5()

#加载参数
model.load_weights(model_save_path)

#测试图片
preNum = int(input("input the number of test pictures:"))
for i in range(preNum):
    image_path = input("the path of test picture:")

    img = Image.open(image_path)

    image = plt.imread(image_path)
    plt.set_cmap('gray')
    plt.imshow(image)

    # 将图片转换成28*28，转换成灰色图像
    img=img.resize((28,28),Image.ANTIALIAS)
    img_arr = np.array(img.convert('L'))
    img_arr = 255 - img_arr

    img_arr=img_arr/255.0

    #使数据和网络结构匹配
    x_predict = img_arr.reshape(1,28,28,1)

    result = model.predict(x_predict)
    pred = tf.argmax(result, axis=1)

##--------------------------------------------Stduent Program-------------------------------------------------------##
#############################################根据提示进行编写程序###########################################################
#   LabName：                                Fashion数据集服装识别实验
#   Task：   1.将预测结果的值显示打印出来。使用tf.Session函数开始运算指令，使用sess.run函数运行计算结果，不能直接输出pred，
# 	        直接输出是pred的格式，并不是运算后的结果，这里需要注意。




########################################################################################################################
##------------------------------------------Student Programl End------------------------------------------------------##


    plt.pause(1)
    plt.close()