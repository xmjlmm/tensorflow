import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, SimpleRNN
import matplotlib.pyplot as plt
import os

#启用动态图机制
tf.enable_eager_execution()

##--------------------------------------------Stduent Program1--------------------------------------------------------##
#############################################根据提示进行编写程序###########################################################
#   LabName：                                One-Hot编码四个字母预测下一个字母实验
#   Task：       1.单词映射到数值id的词典(单词可用简称w_to_id表示)



########################################################################################################################
##------------------------------------------Student Programl End------------------------------------------------------##

# id编码为one-hot
id_to_onehot = {0: [1., 0., 0., 0., 0.], 1: [0., 1., 0., 0., 0.], 2: [0., 0., 1., 0., 0.], 3: [0., 0., 0., 1., 0.],
                4: [0., 0., 0., 0., 1.]}
##--------------------------------------------Stduent Program2--------------------------------------------------------##
#############################################根据提示进行编写程序###########################################################
#   LabName：                                One-Hot编码四个字母预测下一个字母实验
#   Task：       1.设置训练集x_train和y_train，总共5种情况，abcd->e,bcde->a,cdea->b,deab->c,eabc->d




########################################################################################################################
##------------------------------------------Student Programl End------------------------------------------------------##


#随机打乱数据,使用相同的种子，保证输入特征和标签一一对应
np.random.seed(7)
np.random.shuffle(x_train)
np.random.seed(7)
np.random.shuffle(y_train)
tf.random.set_random_seed(7)

# 使x_train符合SimpleRNN输入要求：[送入样本数， 循环核时间展开步数， 每个时间步输入特征个数]。
# 此处整个数据集送入，送入样本数为len(x_train)；输入4个字母出结果，循环核时间展开步数为4; 表示为独热码有5个输入特征，每个时间步输入特征个数为5
x_train = np.reshape(x_train, (len(x_train), 4, 5))
y_train = np.array(y_train)

#搭建RNN循环神经网络，RNN记忆体的个数为3个，全连接网络的神经元必须为5个，为5个字母的概率
model = tf.keras.Sequential([
    SimpleRNN(3),
    Dense(5, activation='softmax')
])

#在compile中配置训练方法。采用adam的优化器，学习率为0.01
#所以loss是sparse_categorical的交叉熵，acc是sparse_categorical
model.compile(optimizer=tf.keras.optimizers.Adam(0.01),
              loss ='sparse_categorical_crossentropy',
              metrics=['sparse_categorical_accuracy'])

#设置训练模型的保存地址
checkpoint_save_path = "./checkpoint/rnn_onehot_4pre1.ckpt"
if os.path.exists(checkpoint_save_path + '.index'):
    print('-------------load the model-----------------')
    model.load_weights(checkpoint_save_path)

#设置断点续训
#save_weights_only：若设置为True，则只保存模型权重，否则将保存整个模型（包括模型结构，配置信息等）
#save_best_only：当设置为True时，将只保存在验证集上性能最好的模型
cp_callback = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_save_path,
                                                 save_weights_only=True,
                                                 save_best_only=True,
                                                 monitor='loss')  # 由于fit没有给出测试集，不计算测试集准确率，根据loss，保存最优模型

#在fit中执行训练过程，告知x_train和y_train是训练集，每个批次32个数值，数据集迭代100
history = model.fit(x_train, y_train, batch_size=32, epochs=100, callbacks=[cp_callback])

#打印网络的结构和参数统计
model.summary()

###############################    show   #########################
# 显示训练集和验证集的acc和loss曲线
acc = history.history['sparse_categorical_accuracy']
loss = history.history['loss']

plt.subplot(1, 2, 1)
plt.plot(acc, label='Training Accuracy')
plt.title('Training Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label='Training Loss')
plt.title('Training Loss')
plt.legend()
plt.show()
