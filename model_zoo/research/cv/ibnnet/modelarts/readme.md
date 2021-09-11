# 在ModelArts上应用



## 创建OBS桶

1. 登录[OBS管理控制台](https://storage.huaweicloud.com/obs)，创建OBS桶。具体请参见[创建桶](https://support.huaweicloud.com/usermanual-obs/obs_03_0306.html)章节。例如，创建名称为“mindspore-dataset”的OBS桶。

   

   ![img](https://r.huaweistatic.com/s/ascendstatic/lst/modelZooImg/public_sys-resources/note_3.0-zh-cn.png)

   创建桶的区域需要与ModelArts所在的区域一致。例如：当前ModelArts在华北-北京四区域，在对象存储服务创建桶时，请选择华北-北京四。

   

2. 创建用于存放数据的文件夹，具体请参见[新建文件夹](https://support.huaweicloud.com/usermanual-obs/obs_03_0316.html)章节。例如，在已创建的OBS桶“mindspore-dataset”中创建如下模型目录。

   

   ![img](res/obs_new_folder.png)

   目录结构说明：

   - code：存放训练脚本目录
   - dataset：存放训练数据集目录
   - log：存放训练日志目录
   - output：训练生成ckpt和pb模型目录

   将ibnnet脚本文件夹上传至“code”目录，数据集“Imagenet2012”上传至“dataset”目录。另外需要注意的是，需要在"dataset"目录下新建两个文件夹：“train”和"eval"，分别存放Imagenet2012的训练集和验证集，其格式应该是下面的样子：

   ```
   ├── dataset
   │   ├── train
   |	|	├── class0
   |	|	|	├── 1.png
   |	|	|	├── 2.png
   |	|	|	└── ...
   |	|	├── ...
   |	|	└── class999
   |	|	|	├── 1.png
   |	|	|	├── 2.png
   |	|	|	└── ...
   │   └── eval
   |	|	├── class0
   |	|	|	├── 1.png
   |	|	|	├── 2.png
   |	|	|	└── ...
   |	|	├── ...
   |	|	└── class999
   |	|	|	├── 1.png
   |	|	|	├── 2.png
   |	|	|	└── ...
   ```

   

## 创建训练作业

1. 使用华为云帐号登录[ModelArts管理控制台](https://console.huaweicloud.com/modelarts)，在左侧导航栏中选择“训练管理 > 训练作业”，默认进入“训练作业”列表。

2. 在训练作业列表中，单击左上角“创建”，进入“创建训练作业”页面。

3. 在创建训练作业页面，填写训练作业相关参数，然后单击“下一步”。

   

   本步骤只提供训练任务部分参数配置说明，其他参数配置详情请参见《[ModelArts AI 工程师用户指南](https://support.huaweicloud.com/modelarts/index.html)》中“使用常用框架训练模型”章节。

   1. 填写基本信息。

      设置训练作业名称。

   2. 填写作业参数。

      ![img](res/modelarts_create_task.png)

      | 参数名称     | 子参数       | 说明                                                         |
      | ------------ | ------------ | ------------------------------------------------------------ |
      | 算法来源     | 常用框架     | AI引擎：Ascend-Powered-Engine，MindSpore-1.3-cann_5.0.2-python3.7-euleros2.8-aarch64 代码目录：上传训练脚本，如：/obs桶/mindspore-dataset/code/启动文件：启动训练的python脚本，如：/obs桶/mindspore-dataset/code/modelarts/start.py |
      | 数据来源     | 数据存储位置 | 选择OBS上数据集存放的目录。                                  |
      | 训练输出位置 | -            | 设置模型输出目录，请尽量选择空目录来作为训练输出路径。       |
      | 运行参数     | -            | 代码中的命令行参数设置值，请根据您编写的算法代码逻辑进行填写，确保参数名称和代码的参数名称保持一致。单击“增加运行参数”可填写多个参数。示例：传入给start.py的参数：train_url：训练输出位置（默认生成）data_url：数据来源（默认生成）可选参数epochs：迭代次数 |
      | 作业日志路径 | -            | 设置训练日志存放的目录。                                     |

   3. 选择用于训练作业的资源。

      选择资源类型为“Ascend”。

      ![img](https://r.huaweistatic.com/s/ascendstatic/lst/modelZooImg/zh-cn_image_0000001102434478.png)

   4. 勾选“保存作业”。

   5. 完成参数填写后，单击“下一步”。

   

4. 在“规格确认”页面，确认填写信息无误后，单击“提交”，完成训练作业的创建。

   

   训练作业一般需要运行一段时间，根据您选择的数据量和资源不同，训练时间将耗时几分钟到几十分钟不等。



## 查看训练任务日志

1. 在ModelArts管理控制台，选择“训练管理 > 训练作业”，进入训练作业列表页面。

2. 在训练作业列表中，单击作业名称，查看该作业的详情。

3. 选择“日志”页签，可查看该作业日志信息。

   

   ![img](https://r.huaweistatic.com/s/ascendstatic/lst/modelZooImg/zh-cn_image_0000001119918494.png)



## 冻结模型

1. 训练生成ckpt。

2. 在训练结束后，脚本会自动的将最新的ckpt文件冻结为air文件，该文件可以在"output"目录下找到。

