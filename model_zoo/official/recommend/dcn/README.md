
Deep and Cross模型

1.模型简介
模型结构：Deep & Cross Network(DCN)是来自于 2017 年 google 和 Stanford 共同完成的一篇工作，用于广告场景下的点击率预估（CTR），对比同样来自 google 的工作 Wide & Deep，DCN 不需要特征工程来获得高阶的交叉特征，对比 FM 系列的模型，DCN 拥有更高的计算效率并且能够提取到更高阶的交叉特征。


DCN架构图如上图所示：最开始是Embedding and stacking layer，然后是并行的Cross Network和Deep Network，最后是Combination Layer把Cross Network和Deep Network的结果组合得到Output。
所用数据集：criteo数据集 地址： http://labs.criteo.com/2014/02/download-dataset/


2.自验结果
环境信息：
Mindspore 版本	Mindspore-gpu 1.0.1
系统	Ubuntu 18.04 server
Python 版本	3.7.5

3. 代码目录结构
.└─dcn  
├─README.md  
├─train.py                           #训练网络
├─eval.py			     #验证网络   
├─src   
  ├─callback.py                     # 定义回调功能    
  ├─deepandcross.py                # Deep and Cross网络    
  ├─dataset.py                      # 创建dcn数据集  
  ├─config.py                       # 初始化参数
  └─metrics.py                      # 定义auc
  └─preprocess.py                   #预处理数据集

4. 训练超参
超参数	数值
Batch size	16000
Epoch	5
Learning rate	0.0001
Loss function	SigmoidCrossEntropyWithLogits
Optimizer	Adam

5.启动方法

数据集生成：
下载criteo数据集到/dcn/data目录并解压到当前目录
在dcn目录下运行 
python src/preprocess.py --data_path=./data/ --dense_dim=13 --slot_dim=26 --train_line_count=45840617


启动训练脚本：
使用默认参数：
python train.py --device_target=GPU --data_path=./data/mindrecord --epochs=5 --batch_size=16000 


启动验证脚本：
使用默认参数：
python eval.py --data_path=./data/mindrecord --ckpt_path=YOUR_CHECKPOINT_PATH(按默认参数训练可设置为./checkpoints/deepcross_train-5_2582.ckpt)


6. 参考文献
https://arxiv.org/pdf/1708.05123.pdf