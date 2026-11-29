import tensorflow as tf
import os
import numpy as np
from matplotlib import pyplot as plt

tf.enable_eager_execution()
np.set_printoptions(threshold=np.inf)

#导入数据，训练集x_train和y_train，测试集x_test和y_test,然后归一化
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

#搭建网络结构，先是拉直层，然后是2层全连接网络，第一次网络的神经元个数为128，第二层
#网络的神经元个数为10个，第一层的激活函数是relu，第二层的激活函数是softmax
model = tf.keras.models.Sequential([
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

#在compile中配置训练方法。采用adam的优化器，y_即为y_train，为数字0,1,2，...，9predict为独热码的概率分布，
#所以loss是sparse_categorical的交叉熵，acc是sparse_categorical
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['sparse_categorical_accuracy'])

#设置训练模型的保存地址
checkpoint_save_path = "./checkpoint/mnist.ckpt"
if os.path.exists(checkpoint_save_path + '.index'):
    print('-------------load the model-----------------')
#设置断点续训    model.load_weights(checkpoint_save_path)


#save_weights_only：若设置为True，则只保存模型权重，否则将保存整个模型（包括模型结构，配置信息等）
#save_best_only：当设置为True时，将只保存在验证集上性能最好的模型
cp_callback = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_save_path,
                                                 save_weights_only=True,
                                                 save_best_only=True)

#在fit中执行训练过程，告知x_train和y_train是训练集，每个批次32个数值，数据集迭代5，x_test和y_test是测试集
history = model.fit(x_train, y_train, batch_size=32, epochs=5, validation_data=(x_test, y_test),
                    callbacks=[cp_callback])

#打印网络的结构和参数统计
model.summary()


###############################################    show   ###############################################

# 显示训练集和验证集的acc和loss曲线
acc = history.history['sparse_categorical_accuracy']
val_acc = history.history['val_sparse_categorical_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

plt.subplot(1, 2, 1)
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.show()
