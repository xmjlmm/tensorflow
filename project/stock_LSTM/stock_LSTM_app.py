import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dropout, Dense, LSTM
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

#启用动态图机制
tf.enable_eager_execution()

# 读取股票文件
maotai = pd.read_csv('./SH600519.csv')

# 后300天的开盘价作为测试集
test_set = maotai.iloc[2518 - 300:, 2:3].values

# 归一化
# 定义归一化：归一化到(0，1)之间
sc = MinMaxScaler(feature_range=(0, 1))
#求得测试集的最大值，最小值这些测试集固有的属性，并在测试集上进行归一化
test_set = sc.fit_transform(test_set)

#设置测试集x_test和y_test
x_test = []
y_test = []

# 测试集：csv表格中后300天数据
##--------------------------------------------Stduent Program-------------------------------------------------------##
#############################################根据提示进行编写程序###########################################################
#   LabName：                                 股票预测实验
#   Task:   1.利用for循环，遍历整个测试集，提取测试集中连续60天的开盘价作为输入特征x_train,
#          第61天的数据作为标签，for循环共构建300-60=240组数据




########################################################################################################################
##------------------------------------------Student Programl End------------------------------------------------------##



# 测试集变array并reshape为符合RNN输入要求：[送入样本数， 循环核时间展开步数， 每个时间步输入特征个数]
x_test, y_test = np.array(x_test), np.array(y_test)
x_test = np.reshape(x_test, (x_test.shape[0], 60, 1))

#搭建RNN循环神经网络，第一层RNN的记忆体个数为80，第二层RNN的记忆体的个数为100
#最后一层全连接网络只有一个神经元，只需要预测一天的股票概率
#return_sequences=True 表示各个时间同步输出ht
model = tf.keras.Sequential([
    LSTM(80, return_sequences=True),
    Dropout(0.2),
    LSTM(100),
    Dropout(0.2),
    Dense(1)
])


#加载参数
checkpoint_save_path = "./checkpoint/LSTM_stock.ckpt"
model.load_weights(checkpoint_save_path)


# ################## predict ######################
# 测试集输入模型进行预测
predicted_stock_price = model.predict(x_test)
# 对预测数据还原---从（0，1）反归一化到原始范围
predicted_stock_price = sc.inverse_transform(predicted_stock_price)
# 对真实数据还原---从（0，1）反归一化到原始范围
real_stock_price = sc.inverse_transform(test_set[60:])
# 画出真实数据和预测数据的对比曲线
plt.plot(real_stock_price, color='red', label='MaoTai Stock Price')
plt.plot(predicted_stock_price, color='blue', label='Predicted MaoTai Stock Price')
plt.title('MaoTai Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('MaoTai Stock Price')
plt.legend()
plt.show()

##########evaluate##############
# calculate MSE 均方误差 ---> E[(预测值-真实值)^2] (预测值减真实值求平方后求均值)
mse = mean_squared_error(predicted_stock_price, real_stock_price)
# calculate RMSE 均方根误差--->sqrt[MSE]    (对均方误差开方)
rmse = math.sqrt(mean_squared_error(predicted_stock_price, real_stock_price))
# calculate MAE 平均绝对误差----->E[|预测值-真实值|](预测值减真实值求绝对值后求均值）
mae = mean_absolute_error(predicted_stock_price, real_stock_price)
print('均方误差: %.6f' % mse)
print('均方根误差: %.6f' % rmse)
print('平均绝对误差: %.6f' % mae)
