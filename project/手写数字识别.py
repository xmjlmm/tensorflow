import tensorflow as tf
from tensorflow.keras import layers, models, Input  # 新增导入Input层
from tensorflow.keras.datasets import mnist

import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib import font_manager


plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


# 1. 加载数据集
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. 数据预处理
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# 3. 模型构建
model = models.Sequential([
    Input(shape=(28, 28, 1)),  # 单独用Input层指定输入形状，解决警告
    layers.Conv2D(32, (3, 3), activation='relu'),  # 移除原input_shape参数
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# 4. 编译模型
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 5. 训练模型
history = model.fit(x_train, y_train, epochs=5, batch_size=64, validation_split=0.1)

# 6. 评估模型
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f'测试集准确率: {test_acc:.4f}')

# 7. 预测示例并可视化
import numpy as np

# 随机选取一张测试图片
idx = np.random.randint(0, x_test.shape[0])
img = x_test[idx]
label = y_test[idx]

pred = model.predict(img[np.newaxis, ...])
pred_label = np.argmax(pred)

plt.imshow(img.squeeze(), cmap='gray')
plt.title(f'真实标签: {label} 预测标签: {pred_label}')
plt.axis('off')
plt.show()