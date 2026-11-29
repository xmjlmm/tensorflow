# tensorflow

本地 TensorFlow / Keras 项目归档。每个项目位于独立的 `projects/*` 分支，点击下表进入对应源码。

## 项目索引

| 项目 | 分支 | 归档文件数 |
| --- | --- | ---: |
| TensorFlow MOOC 课程完整代码 | [projects/mooc-tensorflow](https://github.com/xmjlmm/tensorflow/tree/projects/mooc-tensorflow) | 86 |
| TensorFlow 基础与优化器练习 | [projects/tensorflow-basics](https://github.com/xmjlmm/tensorflow/tree/projects/tensorflow-basics) | 21 |
| 计算机科学课程实验个人版本 | [projects/coursework-variants](https://github.com/xmjlmm/tensorflow/tree/projects/coursework-variants) | 10 |
| 激活函数与可视化实验 | [projects/activation-experiments](https://github.com/xmjlmm/tensorflow/tree/projects/activation-experiments) | 5 |
| 机器学习实验六独立脚本 | [projects/machine-learning-experiments](https://github.com/xmjlmm/tensorflow/tree/projects/machine-learning-experiments) | 3 |
| Keras YOLOv3 检测与训练 | [projects/keras-yolo3](https://github.com/xmjlmm/tensorflow/tree/projects/keras-yolo3) | 23 |
| Iris 原生 TensorFlow | [projects/iris-native](https://github.com/xmjlmm/tensorflow/tree/projects/iris-native) | 1 |
| Iris Keras | [projects/iris-keras](https://github.com/xmjlmm/tensorflow/tree/projects/iris-keras) | 1 |
| MNIST 原生 TensorFlow | [projects/mnist-native](https://github.com/xmjlmm/tensorflow/tree/projects/mnist-native) | 2 |
| MNIST Keras | [projects/mnist-keras](https://github.com/xmjlmm/tensorflow/tree/projects/mnist-keras) | 2 |
| Fashion CNN | [projects/fashion-cnn](https://github.com/xmjlmm/tensorflow/tree/projects/fashion-cnn) | 2 |
| CIFAR10 LeNet5 | [projects/cifar10-lenet5](https://github.com/xmjlmm/tensorflow/tree/projects/cifar10-lenet5) | 2 |
| 单步 One-hot RNN | [projects/onehot-rnn](https://github.com/xmjlmm/tensorflow/tree/projects/onehot-rnn) | 2 |
| 多步 One-hot RNN | [projects/multistep-rnn](https://github.com/xmjlmm/tensorflow/tree/projects/multistep-rnn) | 2 |
| 股票 LSTM | [projects/stock-lstm](https://github.com/xmjlmm/tensorflow/tree/projects/stock-lstm) | 2 |
| 人脸识别 Keras | [projects/face-recognition](https://github.com/xmjlmm/tensorflow/tree/projects/face-recognition) | 4 |
| 人脸年龄、性别与微笑多任务学习 | [projects/multitask-face-analysis](https://github.com/xmjlmm/tensorflow/tree/projects/multitask-face-analysis) | 17 |
| Seq2Seq 聊天机器人 | [projects/seq2seq-chatbot](https://github.com/xmjlmm/tensorflow/tree/projects/seq2seq-chatbot) | 9 |
| LSTM 预测系统 | [projects/passenger-lstm](https://github.com/xmjlmm/tensorflow/tree/projects/passenger-lstm) | 2 |
| 手写数字识别与交互工具 | [projects/handwritten-digit-tools](https://github.com/xmjlmm/tensorflow/tree/projects/handwritten-digit-tools) | 2 |
| Actor-Critic 强化学习 | [projects/actor-critic](https://github.com/xmjlmm/tensorflow/tree/projects/actor-critic) | 1 |
| 数学建模 LSTM、PSO 与遗传算法神经网络 | [projects/modeling-neural-networks](https://github.com/xmjlmm/tensorflow/tree/projects/modeling-neural-networks) | 4 |
| PSO 优化 LSTM 独立版本 | [projects/pso-lstm-variant](https://github.com/xmjlmm/tensorflow/tree/projects/pso-lstm-variant) | 1 |

## 归档说明

- 整理日期：2026-11-29；共 23 个分支、204 份源码及配套说明/配置文件（不含各分支新增的 README、校验清单和忽略规则）。
- 搜索了本地学习、数模、Python 工程与已有源码整理目录，核对 TensorFlow/Keras 导入与项目边界；相同项目的镜像副本不重复发布。
- 各分支保留项目内目录结构，源码位于 `project/`，SHA-256 文件清单位于 `SOURCE_MANIFEST.json`。
- 数据集、模型权重、个人照片、实验报告、虚拟环境、训练日志与压缩包不包含在本次归档中。
- Notebook 发布副本清除了输出、附件与临时元数据，本地原件未改动。
- 这是历史项目归档，包含 TF 1.x / 旧 Keras API；安装依赖、调整数据路径后再运行。未执行训练或效果评估。
- 静态检查使用 Python 3.12。已记录的原始问题：MNIST 验证脚本的函数体不完整；多任务人脸项目的预处理 Notebook 包含 IPython 专用命令。
- 原项目内已有 README 与许可证保留；某些旧说明指向原整理目录的上级文件，这些链接不属于本仓库，当前文件以本分支清单为准。
- 未为原始代码新增许可证，第三方代码授权请查看对应项目中的许可证与来源说明。
