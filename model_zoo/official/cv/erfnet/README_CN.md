# 目录

<!-- TOC -->

- [目录](#目录)
- [ERFNet描述](#erfnet描述)
    - [概述](#概述)
    - [论文](#论文)
    - [关于精度](#关于精度)
- [环境](#环境)
- [数据集](#数据集)
- [脚本说明](#脚本说明)
- [训练](#训练)
- [验证](#验证)
    - [验证单个ckpt](#验证单个ckpt)
- [推理](#推理)

<!-- /TOC -->

# ERFNet描述

## 概述

ERFNet可以看作是对ResNet结构的又一改变，同时也是对ENet的改进。ERFNet提出了Factorized Residual Layers,
内部全部使用1D的cov(非对称卷积), 以此来降低参数量, 提高速度. 在模型结构上删除了encode中的层和decode层之间的long-range链接,
同时所有的downsampling模块都是一组并行的max pooling和conv。

使用mindpsore复现ERFNet[[论文]](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera17iv.pdf).
这个项目完全迁移于原作者对ERFNet的Pytorch实现[[HERE](https://github.com/Eromera/erfnet_pytorch)].

## 论文

**"ERFNet: Efficient Residual Factorized ConvNet for Real-time Semantic Segmentation"**, E. Romera, J. M. Alvarez, L. M. Bergasa and R. Arroyo, Transactions on Intelligent Transportation Systems (T-ITS), **[Accepted paper, to be published in Dec 2017]**. [[pdf]](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera17tits.pdf)

## 关于精度

| (Val IOU/Test IOU) | [erfnet_pytorch](https://github.com/Eromera/erfnet_pytorch) | [论文](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera17iv.pdf) |
|-|-|-|
| **512 x 1024** |  **72.1/69.8** | * |
| **1024 x 2048** | * | **70.0/68.0** |

[erfnet_pytorch](https://github.com/Eromera/erfnet_pytorch)是作者对erfnet的pytroch实现,
上表显示了其readme中称能达到的结果和论文中声称的结果.

测试和训练时图片的输入大小尺寸会影响精度, cityscapes数据集中的图片尺寸全部是2048x1024. 论文和pytorch的具体实现, 对于图片尺寸的处理也有所不同.

论文中声称对图片和标签进行2倍下采样(1024x512)再进行训练, 测试时在1024x512下进行推断, 然后对prediction进行插值到2048x1024再和label计算IOU.在pytorch的实现中, 训练和测试均在下采样后的1024x512下进行.

实测Pytorch实现在val上能达到70.7%的IOU.使用mindspore对erfnet进行复现, 多卡训练精度达到70.9%的IOU, 单卡精度则更高.

# 环境

Ascend

# 数据集

[**The Cityscapes dataset**](https://www.cityscapes-dataset.com/): 

进入网站[**Cityscapes**](https://www.cityscapes-dataset.com/)官网后, 需要先注册登录, 然后进入download, 选择**leftImg8bit_trainvaltest.zip**和**gtFine_trainvaltest.zip**进行下载. 下载完毕后要解压数据, 在本地的目录如下所示

```sh
└── cityscapes
    ├── gtFine .................................. ground truth
    └── leftImg8bit ............................. 训练集&测试集&验证集
```

将**gtFine_trainvaltest.zip**解压到cityscapes/gtFine下, 将**leftImg8bit_trainvaltest.zip**解压到cityscapes/leftImg8bit下.

随后需要使用build_mrdata.py脚本生成mindrecord文件. build_mrdata.py脚本的使用样例如下,

```sh
python build_mrdata.py \
--dataset_path /path/to/cityscapes/ \
--subset train \
--output_name train.mindrecord
```

脚本会在/path/to/cityscapes/数据集根目录下, 找到训练集, 在output_name指出的路径下生成mindrecord文件,
然后再把mindrecord文件移动到项目根目录下的data文件夹下, 来让脚本中的相对路径能够寻找到

# 脚本说明

```sh
├── ERFNet_70.9.ckpt                          // 交付ckpt文件
├── eval.py                                   // 测试脚本
├── README.md                                 // 描述文件
├── requirements.txt                          // python环境依赖
├── scripts
│   ├── run_8p.sh                                 // 八卡训练脚本
│   └── run.sh                                    // 单卡训练脚本
├── src
│   ├── build_mrdata.py                           // 生成mindrecord数据集
│   ├── config.py                                 // 配置参数脚本
│   ├── dataset.py                                // 数据集脚本
│   ├── export.py                                 // 生成模型文件脚本
│   ├── infer.py                                  // 推断脚本
│   ├── iouEval.py                                // metric计算脚本
│   ├── model.py                                  // 模型脚本
│   ├── show.py                                   // 结果可视化脚本
│   └── util.py                                   // 工具函数脚本
└── train.py                                      // 训练脚本
```

# 训练

训练之前需要生成mindrecord数据文件并放到项目根目录的data文件夹下, 然后修改启动脚本中与数据集路径和并行配置文件的路径.

例如, 你要使用8卡进行训练, 那么要修改scripts/run_8p.sh中的

```sh
RANK_TABLE_FILE="../../rank_table_8pcs.json"
cityscapes_path="/path/to/cityscapes"
```

两个配置.cityscapes_path指出了数据集根目录的位置, RANK_TABLE_FILE则是mindspore分布式训练的配置文件.

最终进入项目根目录, 键入

```py
nohup bash scripts/run_8p.sh &
```

在项目根目录下会生成log文件夹, log/log0/log.txt即为程序log文件, 键入

```sh
tail -f log/log0/log.txt
```

显示训练状态.

# 验证

训练之后, 脚本会调用验证代码, 对不同的ckpt文件, 会加上后缀.metrics.txt, 其中包含测试精度.

## 验证单个ckpt

键入

```sh
python eval.py \
    --data_path /path/cityscapes \
    --run_distribute false \
    --encode false \
    --model_root_path /path/ERFNet/ERFNet_70.9.ckpt \
    --device_id 1
```

data_path为数据集根目录, model_root_path为ckpt文件路径.

验证完毕后, 会在ckpt文件同目录下生成后缀metrics.txt文件, 其中包含测试点数.

```txt
mean_iou 0.7090318296884867
mean_loss 0.296806449357143
iou_class tensor([0.9742, 0.8046, 0.9048, 0.4574, 0.5067, 0.6105, 0.6239, 0.7221, 0.9134,
        0.5903, 0.9352, 0.7633, 0.5624, 0.9231, 0.6211, 0.7897, 0.6471, 0.4148,
        0.7069], dtype=torch.float64)
```

# 推理

键入

```sh
python src/infer.py \
  --data_path /path/to/imgs \ 
  --model_path /path/to/ERFNet.ckpt / 
  --output_path /output/path \
  --device_id 3
```

脚本会读取/path/to/imgs下的图片, 使用/path/to/ERFNet.ckpt模型进行推理, 得到的可视化结果输出到/output/path下.

