# 使用MindSpore构建LeNet-5模型实现分类任务


## 1. 实验介绍

* 实验目的：

  * 加强对基于Mindspore的神经网络模型构建流程的理解

  - 掌握如何用Mindspore实现卷积神经网络的构建
  - 学会利用checkpoint函数保存模型参数
  - 掌握如何利用模型预测单张图像的分类结果

* 实验环境：python 3.7.5 MindSpore 1.1.1

* 数  据  集：Cifar-10  10类，每类6000个图像，共50000张训练图像和10000张测试图

## 2.设计实现

实验步骤：

* 数据集展示
* 数据集载入预处理
* 构建LeNet5模型
* 训练模型
  - 设置mindspore环境
  - 设计损失函数与优化器
  - 设置callback函数
  - 模型训练
* 测试网络模型
* 模型优化
  - 改善网络
* 重新训练与测试
* 预测效果可视化

## 3.实验过程

### 1.导入实验环境

mindspore包主要用于本次实验卷积神经网络的构建，包括很多子模块，在该实验当中，mindspore.dataset主要模块cifar-10数据集的载入与处理，也可以自定义数据集。mindspore.common包中会有诸如type形态转变、权重初始化等的常规工具；mindspore.Tensor提供了mindspore网络可用的张量， context用于设定，mindspore的运行环境与运行设备，Model用来承载网络结构，并能够调用优化器，损失函数，评价指标，mindspord.nn当中主要会包括网络可能涉及到的各类网络层，诸如卷积层，池化层，全连接层;也包括损失函数，激活函数等。mindspore.train.callback下面会涉及到各类回调函数，如checkpoint,lossMonitor等，主要用于在每个epoch训练完的时候自动执行。其他numpy用来处理数组问题，matplotlib用于画图。

```python
import mindspore
# 载入mindspore的默认数据集
import mindspore.dataset as ds

import mindspore.dataset.transforms.c_transforms as C # 常用转化算子
import mindspore.dataset.vision.c_transforms as CV # 图像转化算子
from mindspore.common import dtype as mstype
# mindspore的tensor
from mindspore import Tensor


# 各类网络层都在nn里面
import mindspore.nn as nn
# 参数初始化的方式

from mindspore.common.initializer import TruncatedNormal
# 设置mindspore运行的环境
from mindspore import context
# 引入训练时候会使用到回调函数，如checkpoint, lossMoniter
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
# 引入模型
from mindspore.train import Model
# 引入评估模型的包
from mindspore.nn.metrics import Accuracy

# numpy
import numpy as np
# 画图用
import matplotlib.pyplot as plt
```



### 2.数据预处理与展示

CIFAR-10数据集由10个类的60000个32x32彩**像组成，每个类有6000个图像。有50000个训练图像和10000个测试图像。数据集分为五个训练批次和一个测试批次，每个批次有10000个图像。测试批次包含来自每个类别的恰好1000个随机选择的图像。训练批次以随机顺序包含剩余图像，但一些训练批次可能包含来自一个类别的图像比另一个更多。总体来说，五个训练集之和包含来自每个类的正好5000张图像。

下载地址 ：url = https://professional-construction.obs.cn-north-4.myhuaweicloud.com/ComputerVision/cifar10_mindspore.zip

类名：airplane  automobile  bird  cat  deer  dog  frog  horse  ship  truck

#### 2.1 数据加载

```python
import os
import zipfile

current_path = os.getcwd()
filename = 'cifar10_mindspore.zip'

#将打包的文件解压
with zipfile.ZipFile(filename, 'r') as f:
    for file in f.namelist():
        f.extract(file, current_path)

# 删除文件
os.remove(os.path.join(current_path,filename)) 

print('data prepared')
```

#### 2.2 图像展示

```python
#创建图像标签列表
category_dict = {0:'airplane',1:'automobile',2:'bird',3:'cat',4:'deer',5:'dog',
                 6:'frog',7:'horse',8:'ship',9:'truck'}

cifar_ds = ds.Cifar10Dataset('./data/10-verify-bin')
# 设置图像大小
plt.figure(figsize=(8,8))
i = 1
# 打印9张子图
for dic in cifar_ds.create_dict_iterator():
    plt.subplot(3,3,i)
    plt.imshow(dic['image'].asnumpy())
    plt.xticks([])
    plt.yticks([])
    plt.axis('off')
    plt.title(category_dict[dic['label'].asnumpy().sum()])
    i +=1
    if i > 9 :
        break

plt.show()
```

![avrstar](./随机展示1.png)

#### 2.3 预处理

定义了两个函数，get_batch用于数据集的读取，使用dataset.Cifar10Dataset()来完成（数据需要预下载）；第二个函数process_dataset是对于图像数据特征处理,其中主要包括尺寸大小变更，平移，归一化与标准化，训练时候的随机裁剪，随机翻转。并且内部对于数据集进行了shuffle，变更了一个批量输出的generator.

#### 2.4 生成训练数据集

引用了上述的函数，训练集的位置在'./data/10-batches-bin'中，我们设置的batch_size=32

```python
data_path='./data/10-batches-bin'
batch_size=32
status="train"

# 生成训练数据集
cifar_ds = get_data(data_path)
ds_train = process_dataset(cifar_ds,batch_size =batch_size, status=status)
```

## 3. 网络搭建

### 3.1 Lenet网络结构

其网络结构包含如下：

1. INPUT（输入层） 32∗32的图片。
2. C1（卷积层）选取6个5∗5卷积核(不包含偏置),得到6个特征图，每个特征图的的一个边为32−5+1=28，也就是神经元的个数由1024减小到了28∗28=784。
3. S2（池化层）池化层是一个下采样层，输出14∗14∗6的特征图。
4. C3（卷积层）选取16个卷积核大小为5∗5，得到特征图大小为10∗10∗16。
5. S4（池化层）窗口大小为2∗2，输出5∗5∗16的特征图。
6. F5（全连接层）120个神经元。
7. F6（全连接层）84个神经元。
8. OUTPUT（全连接层）10个神经元，10分类问题。

### 3.2 网络搭建

主要代码

```python
class LeNet5(nn.Cell):
    """
    Lenet network

    Args:
        num_class (int): Num classes. Default: 10.

    Returns:
        Tensor, output tensor
    Examples:
        >>> LeNet(num_class=10)

    """
    def __init__(self, num_class=10, channel=3):
        super(LeNet5, self).__init__()
        self.num_class = num_class
        self.conv1 = conv(channel, 6, 5)
        self.conv2 = conv(6, 16, 5)
        self.fc1 = fc_with_initialize(16 * 5 * 5, 120)
        self.fc2 = fc_with_initialize(120, 84)
        self.fc3 = fc_with_initialize(84, self.num_class)
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()

    def construct(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

# 构建网络
network = LeNet5(10)
```

### 3.3 模型训练与测试

#### 3.3.1 定义损失函数与优化器

这一部分主要给出了用于训练网路的损失函数优化器，本次使用的损失函数为 nn.SoftmaxCrossEntropyWithLogits损失函数，即把网络输出层的值经过softmax函数之后计算真实值与预测值之间的交叉熵损失。优化器使用了Momentum,即动量优化器。

另外我们同时设置了mindspore网路的设备与图的模型，context.GRAPH_MODE指向静态图模型，即在运行之前会把全部图建立编译完毕。设备指定为CPU.

```python
# 设置模型的设备与图的模式
context.set_context(mode=context.GRAPH_MODE, device_target='CPU')
# 使用交叉熵函数作为损失函数
net_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
# 优化器为momentum
net_opt = nn.Momentum(params=network.trainable_params(), learning_rate=0.01, momentum=0.9)
# 监控每个epoch训练的时间
time_cb = TimeMonitor(data_size=ds_train.get_dataset_size())
```

#### 3.3.2 定义保存路径与训练

这一部分主要函数训练时候的callback函数CheckpointConfig，ModelCheckpoint。Model函数中，确定网路模型，损失函数，优化器，评估指标。

```python
# 设置CheckpointConfig，callback函数。save_checkpoint_steps=训练总数/batch_size
config_ck = CheckpointConfig(save_checkpoint_steps=1562,
                             keep_checkpoint_max=10)
ckpoint_cb = ModelCheckpoint(prefix="checkpoint_lenet_original", directory='./results',config=config_ck)
# 建立可训练模型
model = Model(network = network, loss_fn=net_loss,optimizer=net_opt, metrics={"Accuracy": Accuracy()})
print("============== Starting Training ==============")

model.train(10, ds_train,callbacks=[time_cb, ckpoint_cb, LossMonitor(per_print_times=200)],dataset_sink_mode=False)
model.eval(ds_train, dataset_sink_mode=False)
```

#### 3.3.3 设置测试集参数并测试

```python
data_path='./data/10-verify-bin'
batch_size=32
status="test"

# 生成测试数据集
cifar_ds = ds.Cifar10Dataset(data_path)
ds_eval = process_dataset(cifar_ds,batch_size=batch_size,status=status)

res = model.eval(ds_eval, dataset_sink_mode=False)
print(res)
```

## 4 模型的优化与重训练

### 4.1 重新定义网络

lenet网络本身并不足以对于cifar-10的图像分类产生出足够的效果，因此需要做进一步改进。总的来说，网络基本维持了lenet的网络结构，增加卷积的个数与卷积核的大小，同时略微增加了网路的深度。

1. 所有的卷积核从5∗5变成3∗3.
2. 增加了一层网路的深度，提升模型的非线性映射能力
3. 提升了卷积核数量，是模型可以提取更多的特征，如64核，128核，512核。

```python
class LeNet5_2(nn.Cell):
    """
    Lenet network


    Args:
        num_class (int): Num classes. Default: 10.

    Returns:
        Tensor, output tensor
    Examples:
        >>> LeNet(num_class=10)

    """
    def __init__(self, num_class=10, channel=3):
        super(LeNet5_2, self).__init__()
        self.num_class = num_class
        self.conv1 = conv(channel, 64, 3)
        self.conv2 = conv(64, 128, 3)
        self.conv3 = conv(128, 128, 3)
        self.fc1 = fc_with_initialize(512, 120)
        self.fc2 = fc_with_initialize(120, 84)
        self.fc3 = fc_with_initialize(84, self.num_class)
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()



    def construct(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x
```

### 4.2 用新网络进行训练

其余损失函数与，优化器等保持不变，以及模型训练的参数保持不变，仅仅将 ModelCheckpoint中保存模型的前缀prefix改为"checkpoint_lenet_verified".

```python
network = LeNet5_2(10)
# 设置模型的设备
context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')
# 使用交叉熵函数作为损失函数
net_loss = nn.SoftmaxCrossEntropyWithLogits(is_grad=False, sparse=True, reduction="mean")
# 优化器为momentum
net_opt = nn.Momentum(params=network.trainable_params(), learning_rate=0.01, momentum=0.9)
# 时间监控，反馈每个epoch的运行时间
time_cb = TimeMonitor(data_size=ds_train.get_dataset_size())
# 设置callback函数。
config_ck = CheckpointConfig(save_checkpoint_steps=1562,
                             keep_checkpoint_max=10)
ckpoint_cb = ModelCheckpoint(prefix="checkpoint_lenet_verified",directory='./results', config=config_ck)
# 建立可训练模型
model = Model(network = network, loss_fn=net_loss,optimizer=net_opt, metrics={"Accuracy": Accuracy()})
print("============== Starting Training ==============")

model.train(10, ds_train,callbacks=[time_cb, ckpoint_cb, LossMonitor(200)],dataset_sink_mode=False)
```

### 4.3 模型测试与可视化

#### 4.3.1 评估模型的有效性

```python
data_path='./data/10-verify-bin'
batch_size=32
status="test"
ds_eval = get_data(data_path)
ds_eval = process_dataset(cifar_ds=ds_eval,batch_size=batch_size,status=status)

res_train = model.eval(ds_train, dataset_sink_mode=False)
res_test = model.eval(ds_eval, dataset_sink_mode=False)
# 评估训练集
print('train results:',res_train)
# 评估测试集
print('test results:',res_test)
```

#### 4.3.2 图片类别预测与可视化

```python
#创建图像标签列表
category_dict = {0:'airplane',1:'automobile',2:'bird',3:'cat',4:'deer',5:'dog',
                 6:'frog',7:'horse',8:'ship',9:'truck'}

cifar_ds = get_data('./data/10-verify-bin')
df_test = process_dataset(cifar_ds,batch_size=1,status='test')

def normalization(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / _range

# 设置图像大小
plt.figure(figsize=(10,10))
i = 1
# 打印9张子图
for dic in df_test:
    # 预测单张图片
    input_img = dic[0]
    output = model.predict(Tensor(input_img))
    output = nn.Softmax()(output)
    # 反馈可能性最大的类别
    predicted = np.argmax(output.asnumpy(),axis=1)[0]

    # 可视化
    plt.subplot(3,3,i)
    # 删除batch维度
    input_image = np.squeeze(input_img.asnumpy(),axis=0).transpose(1,2,0)
    # 重新归一化，方便可视化
    input_image = normalization(input_image)
    plt.imshow(input_image)
    plt.xticks([])
    plt.yticks([])
    plt.axis('off')
    plt.title('True label:%s,\n Predicted:%s'%(category_dict[dic[1].asnumpy().sum()],category_dict[predicted]))
    i +=1
    if i > 9 :
        break

plt.show()
```

![avrstar](./预测结果.png)



## 5 结果对比

优化前：

```
{'Accuracy': 0.5837339743589743}
```

优化后：

```
train results: {'Accuracy': 0.7209707106274008}
test results: {'Accuracy': 0.7355769230769231}
```

优化后增加训练次数 10->15

```
train results: {'Accuracy': 0.7640645006402048}
test results: {'Accuracy': 0.7675280448717948}
```

## 6 总结

* 加强对基于Mindspore的神经网络模型构建流程的理解

- 掌握如何用Mindspore实现卷积神经网络的构建
- 学会利用checkpoint函数保存模型参数
- 掌握如何利用模型预测单张图像的分类结果
- 和手写数字集相比，Cifar10要复杂一点，量也大，就需要更深的复杂的网络才能得到更好的结果
- CPU利用率是真高100%，就是CPU版本运行的有点慢，就没有进行尝试一些更复杂的网络
- 要是能支持GPU就好了。而且华为云的使用以及框架函数的熟悉都比较费时间。



## 人工智能1902 吕光涛 0121910900210