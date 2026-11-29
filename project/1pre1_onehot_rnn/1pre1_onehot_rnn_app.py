import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, SimpleRNN

#启用动态图机制
tf.enable_eager_execution()

#字母表查找
input_word = "abcde"
# 单词映射到数值id的词典
w_to_id = {'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 4}
# id编码为one-hot
id_to_onehot = {0: [1., 0., 0., 0., 0.], 1: [0., 1., 0., 0., 0.], 2: [0., 0., 1., 0., 0.], 3: [0., 0., 0., 1., 0.],
                4: [0., 0., 0., 0., 1.]}

#搭建RNN循环神经网络，RNN记忆体的个数为3个，全连接网络的神经元必须为5个，为5个字母的概率
model = tf.keras.Sequential([
    SimpleRNN(3),
    Dense(5, activation='softmax')
])

#加载参数
model_save_path = "./checkpoint/rnn_onehot_1pre1.ckpt"
model.load_weights(model_save_path)

#输入预测的次数和预测的字母
preNum = int(input("input the number of test alphabet:"))
for i in range(preNum):
    alphabet1 = input("input test alphabet:")
    alphabet = [id_to_onehot[w_to_id[alphabet1]]]
    # 使alphabet符合SimpleRNN输入要求：[送入样本数，循环核时间展开步数， 每个时间步输入特征个数]。此处验证效果送入了1个样本，送入样本数为1；输入1个字母出结果，
    # 所以循环核时间展开步数为1; 表示为独热码有5个输入特征，每个时间步输入特征个数为5
##--------------------------------------------Stduent Program-------------------------------------------------------##
#############################################根据提示进行编写程序###########################################################
#   LabName：                                 One-Hot编码一个字母预测下一个字母实验
#   Task：   1.使alphabet符合SimpleRNN输入要求：[送入样本数，循环核时间展开步数， 每个时间步输入特征个数]。
#           此处验证效果送入了1个样本，送入样本数为1；输入1个字母出结果，所以循环核时间展开步数为1; 表示为独热码有5个输入特征，每个时间步输入特征个数为5

    alphabet = np.reshape(alphabet, (1, 1, 5))
    result = model.predict(alphabet)
    pred = tf.argmax(result, axis=1)



########################################################################################################################
##------------------------------------------Student Programl End------------------------------------------------------##

    pred = int(pred)
    tf.print(alphabet1 + '->' + input_word[pred])
