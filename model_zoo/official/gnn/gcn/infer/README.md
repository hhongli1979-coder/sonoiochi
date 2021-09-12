# 离线推理

## 推理脚本及样例代码

```shell
.
├── infer                # MindX高性能预训练模型新增  
│   └── README.md        # 离线推理文档
│   ├── convert          # 转换om模型命令脚本
│   ├── data             
│   │   ├── model        # 模型文件
│   │   └── input        # 模型输入数据集
│   │   └── config       # 模型相关配置文件（pipeline）
│   ├── mxbase           # 基于mxbase推理
│   │   ├── citeseer_infer.cpp
│   │   ├── cora_infer.cpp            
│   │   ├── run.sh
│   └── sdk              # 基于sdk run包推理
│   │   ├── main_infer.py
│   │   ├── run.sh
│   └── util             # 工具包
```
## 转换模型
```text
cd ./infer/convert
# 对Cora模型进行转换
sh run.sh cora
# 对Citeseer模型进行转换
sh run.sh citeseer
```
## 启动SDK推理
```text
cd ./infer/sdk
# 通过 vim run.sh 更改 MX_SDK_HOME 路径, MX_SDK_HO 设置为 MX_SDK 安装路径
# 对Cora数据集进行推理
sh run.sh cora
# 对Citeseer数据集进行推理
sh run.sh citeseer
```
## 启动MxBase推理
```text
cd ./infer/mxbase
# 通过 vim run.sh 更改 MX_SDK_HOME 路径, MX_SDK_HO 设置为 MX_SDK 安装路径
# 对Cora数据集进行推理
sh run.sh cora
# 对Citeseer数据集进行推理
sh run.sh citeseer
```
