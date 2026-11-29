import numpy as np
import matplotlib.pyplot as plt
from keras import Sequential
from pandas import read_csv
import tensorflow as tf
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import LSTM
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
# 用于下载数据集的Python标准库
import urllib.request
import os


# 解决matplotlib中文显示乱码和负号显示异常的问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示字体（黑体）
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

# ---------------------- 新增：自动下载AirPassengers数据集 ----------------------
def download_airline_dataset():
    # 数据集的公开可靠URL（来自jbrownlee数据集仓库，稳定可用）
    dataset_url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv'
    # 数据集保存到本地的文件名
    local_filename = 'airline-passengers.csv'

    # 检查本地是否已存在该文件，避免重复下载
    if os.path.exists(local_filename):
        print(f"✅ 文件 '{local_filename}' 已存在，跳过下载")
        return

    try:
        print(f"开始下载数据集到：{local_filename}")
        # 下载文件并保存到本地指定路径
        urllib.request.urlretrieve(dataset_url, local_filename)
        print(f"下载完成！文件保存路径：{os.path.abspath(local_filename)}")
    except Exception as e:
        print(f"下载失败！错误信息：{str(e)}")
        print("请手动访问以下链接下载数据集，并保存为 airline-passengers.csv 到当前目录：")
        print(dataset_url)
        exit(1)  # 下载失败则终止程序

# 调用函数下载数据集（若已存在则自动跳过）
download_airline_dataset()

# ---------------------- 核心代码（修复数据泄露问题，其余逻辑保持不变） ----------------------
# 将时间序列数组转换为监督学习格式的数据集（输入X和标签Y）
def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []  # dataX：输入特征（历史时间步数据），dataY：标签（未来时间步数据）
    # 遍历数据集，构建输入输出对（确保不越界）
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), 0]  # 输入X：取第i到i+look_back个时间步的数据
        dataX.append(a)
        dataY.append(dataset[i + look_back, 0])  # 标签Y：取第i+look_back个时间步的数据（预测目标）
    return np.array(dataX), np.array(dataY)  # 返回转换后的输入特征和标签

# 固定随机种子，保证实验结果可重复
tf.random.set_seed(7)

# 加载数据集（读取本地已下载的CSV文件）
dataframe = read_csv('airline-passengers.csv', usecols=[1], engine='python')
dataset = dataframe.values
dataset = dataset.astype('float32')

# 修复数据泄露问题：先拆分训练集和测试集，再进行归一化
# 时间序列数据必须按顺序拆分，前80%为训练集，后20%为测试集
train_size = int(len(dataset) * 0.8)
test_size = len(dataset) - train_size
train, test = dataset[0:train_size, :], dataset[train_size:len(dataset), :]

# 数据归一化（缩放到0-1区间）：LSTM对数据尺度敏感，必须预处理
scaler = MinMaxScaler(feature_range=(0, 1))
train = scaler.fit_transform(train)
test = scaler.transform(test)

# 构建监督学习格式的输入输出数据（look_back=1表示用前1个时间步预测下1个）
look_back = 1
trainX, trainY = create_dataset(train, look_back)  # 训练集输入输出
testX, testY = create_dataset(test, look_back)     # 测试集输入输出

# 调整输入数据维度：LSTM模型要求输入格式为 [样本数, 时间步长, 特征数]（三维数组）
trainX = np.reshape(trainX, (trainX.shape[0], 1, trainX.shape[1]))
testX = np.reshape(testX, (testX.shape[0], 1, testX.shape[1]))

# 构建并训练LSTM网络
model = Sequential()  # 初始化序贯模型（线性堆叠层结构）
model.add(LSTM(4, input_shape=(1, look_back)))
model.add(Dense(1))

# 损失函数：均方误差（MSE）  优化器：Adam
model.compile(loss='mean_squared_error', optimizer='adam')

# 训练模型
model.fit(trainX, trainY, epochs=100, batch_size=1, verbose=1)

# 模型预测：用训练好的模型对训练集和测试集进行预测
trainPredict = model.predict(trainX)
testPredict = model.predict(testX)

# 逆归一化：将预测值和真实值还原为原始数据尺度（以便计算真实误差和可视化）
trainPredict = scaler.inverse_transform(trainPredict)
trainY = scaler.inverse_transform([trainY])
testPredict = scaler.inverse_transform(testPredict)
testY = scaler.inverse_transform([testY])

# 计算均方根误差（RMSE）：评估模型预测精度，RMSE越小说明预测越准确
trainScore = np.sqrt(mean_squared_error(trainY[0], trainPredict[:, 0]))
print('训练集得分：%.2f RMSE' % (trainScore))
testScore = np.sqrt(mean_squared_error(testY[0], testPredict[:, 0]))
print('测试集得分：%.2f RMSE' % (testScore))


trainPredictPlot = np.empty_like(dataset)
trainPredictPlot[:, :] = np.nan
trainPredictPlot[look_back:len(trainPredict) + look_back, :] = trainPredict


testPredictPlot = np.empty_like(dataset)
testPredictPlot[:, :] = np.nan
testPredictPlot[len(trainPredict) + (look_back * 2) + 1:len(dataset) - 1, :] = testPredict

# 绘制可视化图表：对比真实值、训练集预测值、测试集预测值
plt.plot(scaler.inverse_transform(np.vstack((train, test))))
plt.plot(trainPredictPlot)
plt.plot(testPredictPlot)
plt.title('航空乘客数量LSTM预测结果')
plt.xlabel('时间步（月份）')
plt.ylabel('乘客数量')
plt.legend(['真实值', '训练集预测值', '测试集预测值'])
plt.show()
