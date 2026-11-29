from PIL import Image
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

#复现前向传播模型
model_save_path = './checkpoint/mnist.ckpt'
model = tf.keras.models.Sequential([
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

#加载参数
model.load_weights(model_save_path)
preNum = int(input("input the number of test pictures:"))

#测试图片
for i in range(preNum):
    image_path = input("the path of test picture:")
    img = Image.open(image_path)

    image = plt.imread(image_path)
    plt.set_cmap('gray')
    plt.imshow(image)

    #将图片转换成28*28，转换成灰色图像
    img = img.resize((28, 28), Image.ANTIALIAS)
    img_arr = np.array(img.convert('L'))

##--------------------------------------------Stduent Program-------------------------------------------------------##
#############################################根据提示进行编写程序###########################################################
#   LabName：                                 MNIST手写数字识别实验（Keras类实现）
#   Task：   1.利用for循环将28*28像素的图片转化为黑底白字，同时为了防止干扰，利用if....else循环使其只有大于200时才变白，为了增加对比




########################################################################################################################
##------------------------------------------Student Programl End------------------------------------------------------##

    img_arr = img_arr / 255.0
    x_predict = img_arr[tf.newaxis, ...]
    result = model.predict(x_predict)
    pred = tf.argmax(result, axis=1)

    sess = tf.Session()
    print('\n')
    print(sess.run(pred))
    print(result)

    plt.pause(1)
    plt.close()
