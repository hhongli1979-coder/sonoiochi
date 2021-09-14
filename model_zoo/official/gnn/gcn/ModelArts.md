# ModelArts脚本

 modelarts 脚本运行于华为云 modelarts 一站式开发平台，提供 gcn 模型训练、模型评估和模型冻结等功能，代码目录结构如下：

```bash
.
gcn
|--util
| |--graph_to_mindrecord             
|    └─-writer_modelarts.py         # 训练数据导出脚本
| 
|-- train_modelarts.py              # 模型训练、评估、测试脚本
|-- export_modelarts.py             # 模型冻结脚本
└─- preprocess_modelarts.py         # 推理数据导出脚本

```

在modelarts环境下执行模型训练及评估操作时，首先应在华为云对象存储服务obs下创建桶（比如S3），然后将代码脚本 gcn 文件夹上传到S3桶内。

在 S3 桶内创建 /logs目录，用于存放训练过程log内容。

##  执行训练数据导出脚本

首先我们需要执行训练数据导出脚本，为 Cora 和 Citeseer 生成 MindRecord 格式的数据集用于训练。

华为云 modelarts 相关配置内容如下：

```
# ==================================创建算法=============================================
# (1) 上传你的代码和数据集到 S3 桶上， 在 /scripts 文件夹下新建名为 data_mr 的文件夹
# (2) 创建方式: 自定义脚本
	  AI引擎：Ascend-Powered-Engine mindspore_1.3.0-cann_5.0.2-py_3.7-euler_2.8.3-aarch64
      代码目录： /S3/gcn/
      启动文件： /S3/gcn/preprocess.py
# (3) 超参：
      名称               类型            必需
      dataset           String          是
      data_dir          String          是
      test_nodes_num    String          是
      result_path       String          是
# (4) 自定义超参：支持
# (5) 输入数据配置:  "映射名称 = '数据来源'", "代码路径参数 = 'graph_api_args'"
# (6) 输出数据配置:  "映射名称 = '模型输出'", "代码路径参数 = 'mindrecord_file'"
# (7) 添加训练约束： 否

# ==================================创建训练作业==========================================
# (1) 算法： 在我的算法中选择前面创建的算法
# (2) 训练输入： '/S3/gcn/scripts/data_mr/'
# (3) 训练输出： '/S3/gcn/infer/data/model/'

# 导出 cora 数据集
# (4) 超参：
         "mindrecord_script = 'cora'"
         "mindrecord_file = 'obs://S3/gcn/scripts/data_mr/'"
         "mindrecord_partitions='1000'"
         "mindrecord_header_size_by_bit='obs://S3/gcn/infer/data/input/'"
         "mindrecord_page_size_by_bit='obs://S3/gcn/infer/data/input/'"
         "graph_api_args='obs://S3/gcn/scripts/data/'"
# 导出 citeseer 数据集
# (4) 超参：
         "mindrecord_script = 'citeseer'"
         "mindrecord_file = 'obs://S3/gcn/scripts/data_mr/'"
         "mindrecord_partitions='1000'"
         "mindrecord_header_size_by_bit='obs://S3/gcn/infer/data/input/'"
         "mindrecord_page_size_by_bit='obs://S3/gcn/infer/data/input/'"
         "graph_api_args='obs://S3/gcn/scripts/data/'"
         
# (5) 设置作业日志路径
```

启动推理数据导出脚本，执行结束后生成所需训练数据并保存在 obs://S3/gcn/scripts/data_mr/ 文件夹下，将该数据下载用于模型训练。

## 执行训练、评估、测试脚本

在 ModelArts 上使用单卡训练。[ModelArts](https://support.huaweicloud.com/modelarts/)

```
# ==================================创建算法=============================================
# (1) 上传你的代码和数据集到 S3 桶上
# (2) 创建方式: 自定义脚本
	  AI引擎：Ascend-Powered-Engine mindspore_1.3.0-cann_5.0.2-py_3.7-euler_2.8.3-aarch64
      代码目录： /S3/gcn/
      启动文件： /S3/gcn/train_modelarts.py
# (3) 超参：
      名称               类型            必需
      dataset           String          是
      data_dir          String          是
      train_dir         String          是
      train_nodes_num   String          是
# (4) 自定义超参：支持
# (5) 输入数据配置:  "映射名称 = '数据来源'", "代码路径参数 = 'data_dir'"
# (6) 输出数据配置:  "映射名称 = '模型输出'", "代码路径参数 = 'train_dir'"
# (7) 添加训练约束： 否

# ==================================创建训练作业==========================================
# (1) 算法： 在我的算法中选择前面创建的算法
# (2) 训练输入： '/S3/gcn/scripts/data_mr/'
# (3) 训练输出： '/S3/gcn/ckpts/'

# 训练 cora 数据集
# (4) 超参：
         "dataset = 'cora'"
         "data_dir = 'obs://S3/gcn/scripts/data_mr/'"
         "train_dir='obs://S3/gcn/ckpts/'"
         "train_nodes_num=140"
# 训练 citeseer 数据集
# (4) 超参：
         "dataset = 'citeseer'"
         "data_dir = 'obs://S3/scripts/data_mr/'"
         "train_dir='obs://S3/gcn/ckpts/'"
         "train_nodes_num=120"
         
# (5) 设置作业日志路径
```

训练结果将保存在脚本路径下，文件夹名称以“ckpts”开头。您可在  /logs 文件夹下的日志文件中找到如下结果：

```text
Epoch:0001 train_loss= 1.95373 train_acc= 0.09286 val_loss= 1.95075 val_acc= 0.20200 time= 7.25737
Epoch:0002 train_loss= 1.94812 train_acc= 0.32857 val_loss= 1.94717 val_acc= 0.34000 time= 0.00438
Epoch:0003 train_loss= 1.94249 train_acc= 0.47857 val_loss= 1.94337 val_acc= 0.43000 time= 0.00428
Epoch:0004 train_loss= 1.93550 train_acc= 0.55000 val_loss= 1.93957 val_acc= 0.46400 time= 0.00421
Epoch:0005 train_loss= 1.92617 train_acc= 0.67143 val_loss= 1.93558 val_acc= 0.45400 time= 0.00430
...
Epoch:0196 train_loss= 0.60326 train_acc= 0.97857 val_loss= 1.05155 val_acc= 0.78200 time= 0.00418
Epoch:0197 train_loss= 0.60377 train_acc= 0.97143 val_loss= 1.04940 val_acc= 0.78000 time= 0.00418
Epoch:0198 train_loss= 0.60680 train_acc= 0.95000 val_loss= 1.04847 val_acc= 0.78000 time= 0.00414
Epoch:0199 train_loss= 0.61920 train_acc= 0.96429 val_loss= 1.04797 val_acc= 0.78400 time= 0.00413
Epoch:0200 train_loss= 0.57948 train_acc= 0.96429 val_loss= 1.04753 val_acc= 0.78600 time= 0.00415
Optimization Finished!
Test set results: cost= 1.00983 accuracy= 0.81800 time= 0.39083
...
```

可以得到最后训练的 cora 模型的测试精度为 0.818 ， citeseet 模型的测试精度为 0.713。

##  执行模型冻结脚本

完成上述模型训练、评估模型精度满足要求的基础上，可以执行模型冻结操作，生成推理服务所需模型文件。

华为云 modelarts 相关配置内容如下：

```
# ==================================创建算法=============================================
# (1) 上传你的代码和数据集到 S3 桶上
# (2) 创建方式: 自定义脚本
	  AI引擎：Ascend-Powered-Engine mindspore_1.3.0-cann_5.0.2-py_3.7-euler_2.8.3-aarch64
      代码目录： /S3/gcn/
      启动文件： /S3/gcn/export_modelarts.py
# (3) 超参：
      名称               类型            必需
      dataset           String          是
      ckpt_dir          String          是
      file_dir          String          是
      file_format       String          是
# (4) 自定义超参：支持
# (5) 输入数据配置:  "映射名称 = '数据来源'", "代码路径参数 = 'ckpt_dir'"
# (6) 输出数据配置:  "映射名称 = '模型输出'", "代码路径参数 = 'file_dir'"
# (7) 添加训练约束： 否

# ==================================创建训练作业==========================================
# (1) 算法： 在我的算法中选择前面创建的算法
# (2) 训练输入： '/S3/gcn/ckpts/'
# (3) 训练输出： '/S3/gcn/infer/data/model/'

# 冻结 cora 模型
# (4) 超参：
         "dataset = 'cora'"
         "data_dir = 'obs://S3/gcn/ckpts/'"
         "train_dir='obs://S3/gcn/infer/data/model/'"
         "file_format='ONNX'"
# 冻结 citeseer 模型
# (4) 超参：
         "dataset = 'citeseer'"
         "data_dir = 'obs://S3/gcn/ckpts/'"
         "train_dir='obs://S3/gcn/infer/data/model/'"
         "file_format='ONNX'"
         
# (5) 设置作业日志路径
```

启动冻结模型脚本，执行结束后冻结模型 cora.air 和 citeseer.air保存在 obs://S3/gcn/infer/data/model/ 文件夹下，将该模型下载并执行 /infer/convert 目录下的 run.sh 脚本，可得出适用于推理服务的OM模型。

##  执行推理数据导出脚本

完成上述模型冻结操作，可以执行推理数据导出脚本，生成推理服务所需格式的测试数据。

华为云 modelarts 相关配置内容如下：

```
# ==================================创建算法=============================================
# (1) 上传你的代码和数据集到 S3 桶上
# (2) 创建方式: 自定义脚本
	  AI引擎：Ascend-Powered-Engine mindspore_1.3.0-cann_5.0.2-py_3.7-euler_2.8.3-aarch64
      代码目录： /S3/gcn/
      启动文件： /S3/gcn/preprocess_modelarts.py
# (3) 超参：
      名称               类型            必需
      dataset           String          是
      data_dir          String          是
      test_nodes_num    String          是
      result_path       String          是
# (4) 自定义超参：支持
# (5) 输入数据配置:  "映射名称 = '数据来源'", "代码路径参数 = 'data_dir'"
# (6) 输出数据配置:  "映射名称 = '模型输出'", "代码路径参数 = 'result_path'"
# (7) 添加训练约束： 否

# ==================================创建训练作业==========================================
# (1) 算法： 在我的算法中选择前面创建的算法
# (2) 训练输入： '/S3/gcn/scripts/data_mr/'
# (3) 训练输出： '/S3/gcn/infer/data/model/'

# 导出 cora 数据集
# (4) 超参：
         "dataset = 'cora'"
         "data_dir = 'obs://S3/gcn/scripts/data_mr/'"
         "test_nodes_num='1000'"
         "result_path='obs://S3/gcn/infer/data/input/'"
# 导出 citeseer 数据集
# (4) 超参：
         "dataset = 'citeseer'"
         "data_dir = 'obs://S3/gcn/scripts/data_mr/'"
         "test_nodes_num='1000'"
         "result_path='obs://S3/gcn/infer/data/input/'"
         
# (5) 设置作业日志路径
```

启动推理数据导出脚本，执行结束后生成推理服务所需测试数据并保存在 obs://S3/gcn/infer/data/input/ 文件夹下，将该数据下载用于推理服务。