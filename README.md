# Seq2Seq 聊天机器人

本分支独立归档本地相关项目，源码在 `project/`，原目录结构保留。

## 使用说明

- 检测到 TensorFlow 1.x API，需要匹配历史版本或自行迁移。
- 代码导入涉及：`CONFIG`, `DataProcessing`, `SequenceToSequence`, `collections`, `data`, `itertools`, `jieba`, `numpy`, `os`, `pickle`, `random`, `re`, `sklearn`, `tensorflow`, `tensorlayer`, `tornado`, `tqdm`。此列表包含标准库和本地模块，并非可直接安装的依赖清单。
- 在对应脚本目录运行；数据集、模型权重、个人图片、训练日志和本地环境未上传，需要自行准备。
- 运行前请核对数据和输出路径。
- 保留原始源码及其注释、已有许可证与说明。未新增授权；引用第三方项目时以其原许可证为准。
- 本次只做归档和静态语法检查，未执行模型训练，也未验证预测结果。
- Notebook 发布副本清除了输出和附件，本地原件未改动。

## 静态检查

所收录 Python 文件通过 Python 3.12 静态语法解析；这不代表依赖或运行环境已经验证。

文件及 SHA-256 校验见 `SOURCE_MANIFEST.json`。全部项目索引见 [main 分支](https://github.com/xmjlmm/tensorflow/tree/main)。
