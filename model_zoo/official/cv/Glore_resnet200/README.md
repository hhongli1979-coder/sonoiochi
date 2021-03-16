#Glore_resnet200模型简介#
## 模型简介 ##
卷积神经网络擅长提取局部关系，但是在处理全局上的区域间关系时显得低效，且需要堆叠很多层才可能完成，而在区域之间进行全局建模和推理对很多计算机视觉任务有益。为了进行全局推理，facebook research、新加坡国立大学和360 AI研究所提出了基于图的全局推理模块-Global Reasoning Unit，可以被插入到很多任务的网络模型中。glore_res200是在ResNet200的Stage2, Stage3中分别均匀地插入了2和3个全局推理模块的用于图像分类任务的网络模型。
## 论文文献 ##
《Graph-Based Global Reasoning Networks》
https://arxiv.org/abs/1811.12814
# 模型结构 #
网络模型的backbone是ResNet200, 在Stage2, Stage3中分别均匀地插入了了2个和3个全局推理模块。插入的方式如图所示，全局推理模块在Stage2和Stage 3中插入方式相同，图中未画出在Stage 3中插入的示例。
# 数据集 #
- 数据集：
	ImageNet2012
	1000个类的彩色图片，图片分辨率为224*224
- 训练集：1281167个图片
- 验证集：50000个图片
- 数据格式：jegp
# 环境需求 #
- 硬件环境
	Ascend
- 深度学习框架
	MindSpore
# 代码说明 #
## 代码目录结构 ##
.
└──Glore_resnet200
  ├── README.md
  ├── script
	├── rank_table_8pcs.json          
	├── run.sh     
  ├── src
	├── init.py                             
	├── dataset.py                         
	├── glore_unit.py                    
	├── lr_generator.py 
	├── resnet200.py
	├── transfrom.py                  
	└── transform_utils.py                        
  ├── eval.py                               
  └── multiple_train.py 
## 超参数配置 ##
- Glore_resnet200 在ImageNet2012上训练的参数配置
- "class_num": 1000,
- "batch_size": 128,
- "loss_scale": 1024,
- "momentum": 0.08,
- "weight_decay": 0.0002,
- "epoch_size": 150,
- "pretrain_epoch_size": 0,
- "save_checkpoint": True,
- "save_checkpoint_epochs": 5,
- "keep_checkpoint_max": 10,
- "save_checkpoint_path": "./",
- "warmup_epochs": 0,
- "lr_decay_mode": "poly",
- "lr_init": 0.1,
- "lr_end": 0,
- "lr_max": 0.4
## 训练过程 ##
- 本地服务器在Ascend上训练
	bash rush.sh [DATASET_PATH] [RANK_SIZE]
- ModelArts在Ascend上训练
	参考ModelArts训练使用手册
## 训练结果 ##
- Glore_resnet200在ImageNet2012上训练（8 pcs）在ModelArts训练
	- epoch: 1 step: 1251, loss is 6.0563216
	- epoch: 2 step: 1251, loss is 5.3812423
	- epoch: 3 step: 1251, loss is 4.782114
	- epoch: 4 step: 1251, loss is 4.4079633
	- epoch: 5 step: 1251, loss is 4.080069
	- ......
- Glore_resnet200在ImageNet2012上训练（8 pcs）在本地服务器训练
	- epoch: 1 step: 1251, loss is 6.183862
	- epoch: 2 step: 1251, loss is 5.536354
	- epoch: 3 step: 1251, loss is 4.992611
	- epoch: 4 step: 1251, loss is 4.423241
	- epoch: 5 step: 1251, loss is 4.042313
	- ......
## 推理过程 ##
- 本地服务器在Ascend上推理
	- 在项目路径下，用命令python3 eval.py 启动推理。
## 推理结果 ##
	- result{'top_1 acc':0.7974158653846154}	