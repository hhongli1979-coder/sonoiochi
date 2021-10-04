# 交付件基本信息

**发布者（Publisher）**：Huawei

**应用领域（Application Domain）**：GNN

**版本（Version）**：1.2

**修改时间（Modified）**：2021.09.17

**大小（Size）(cora)**：91 KB (ckpt)/ 91 KB (onnx)/ 99 KB (air\)/ 129 KB \(om)

**大小（Size）(citeseer)**：232 KB (ckpt)/ 233 KB (onnx)/ 241 KB (air\)/ 194 KB \(om)

**框架（Framework）**：MindSpore\_1.2.0

**模型格式（Model Format）**：ckpt/onnx/air/om

**精度（Precision）**：Mixed/FP16

**处理器（Processor）**：昇腾910/昇腾310

**应用级别（Categories）**：Released

**描述（Description）**：基于MindSpore框架的GCN隐性反馈协同过滤网络模型训练并保存模型，通过ATC工具转换，可在昇腾AI设备上运行，支持使用MindX SDK及MxBase进行推理

# 概述

## 简述

图卷积网络（GCN）于2016年提出，旨在对图结构数据进行半监督学习。它提出了一种基于卷积神经网络有效变体的可扩展方法，可直接在图上操作。该模型在图边缘的数量上线性缩放，并学习隐藏层表示，这些表示编码了局部图结构和节点特征。

[论文](https://arxiv.org/abs/1609.02907): Thomas N. Kipf, Max Welling.2016.Semi-Supervised Classification with Graph Convolutional Networks.In ICLR 2016.

通过Git获取对应commit_id的代码方法如下：

```
git clone {repository_url}     # 克隆仓库的代码
cd {repository_name}           # 切换到模型的代码仓目录
git checkout  {branch}         # 切换到对应分支
git reset --hard ｛commit_id｝  # 代码设置到对应的commit_id
cd ｛code_path｝                # 切换到模型代码所在路径，若仓库下只有该模型，则无需切换
```

# 推理

## 准备容器环境

1. 下载源码包。

   单击“下载模型脚本”和“下载模型”，下载所需软件包。

2. 将源码上传至推理服务器任意目录并解压（如：“/home/data/cz“）。

3. 下载所需的软件包。

   下载MindX SDK开发套件（mxManufacture）。

4. 编译镜像。

   **docker build -t** *infer_image* **--build-arg FROM_IMAGE_NAME=** *base_image:tag* **--build-arg SDK_PKG=** *sdk_pkg* **.**

   **表 1**  参数说明

   <table><thead align="left"><tr id="zh-cn_topic_0304403934_row9243114772414"><th class="cellrowborder" valign="top" width="40%" id="mcps1.2.3.1.1"><p id="zh-cn_topic_0304403934_p524364716241"><a name="zh-cn_topic_0304403934_p524364716241"></a><a name="zh-cn_topic_0304403934_p524364716241"></a>参数</p>
   </th>
   <th class="cellrowborder" valign="top" width="60%" id="mcps1.2.3.1.2"><p id="zh-cn_topic_0304403934_p172431247182412"><a name="zh-cn_topic_0304403934_p172431247182412"></a><a name="zh-cn_topic_0304403934_p172431247182412"></a>说明</p>
   </th>
   </tr>
   </thead>
   <tbody><tr id="zh-cn_topic_0304403934_row52431473244"><td class="cellrowborder" valign="top" width="40%" headers="mcps1.2.3.1.1 "><p id="p144312172333"><a name="p144312172333"></a><a name="p144312172333"></a><em id="i290520133315"><a name="i290520133315"></a><a name="i290520133315"></a>infer_image</em></p>
   </td>
   <td class="cellrowborder" valign="top" width="60%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0304403934_p10243144712410"><a name="zh-cn_topic_0304403934_p10243144712410"></a><a name="zh-cn_topic_0304403934_p10243144712410"></a>推理镜像名称，根据实际写入。</p>
   </td>
   </tr>
   <tr id="zh-cn_topic_0304403934_row1624394732415"><td class="cellrowborder" valign="top" width="40%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0304403934_p92434478242"><a name="zh-cn_topic_0304403934_p92434478242"></a><a name="zh-cn_topic_0304403934_p92434478242"></a><em id="i78645182347"><a name="i78645182347"></a><a name="i78645182347"></a>base_image</em></p>
   </td>
   <td class="cellrowborder" valign="top" width="60%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0304403934_p324313472240"><a name="zh-cn_topic_0304403934_p324313472240"></a><a name="zh-cn_topic_0304403934_p324313472240"></a>基础镜像，可从Ascend Hub上下载。</p>
   </td>
   </tr>
   <tr id="row2523459163416"><td class="cellrowborder" valign="top" width="40%" headers="mcps1.2.3.1.1 "><p id="p55241359203412"><a name="p55241359203412"></a><a name="p55241359203412"></a><em id="i194517711355"><a name="i194517711355"></a><a name="i194517711355"></a>tag</em></p>
   </td>
   <td class="cellrowborder" valign="top" width="60%" headers="mcps1.2.3.1.2 "><p id="p1952435919341"><a name="p1952435919341"></a><a name="p1952435919341"></a>镜像tag，请根据实际配置，如：21.0.1。</p>
   </td>
   </tr>
   <tr id="zh-cn_topic_0304403934_row132436473240"><td class="cellrowborder" valign="top" width="40%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0304403934_p1824319472242"><a name="zh-cn_topic_0304403934_p1824319472242"></a><a name="zh-cn_topic_0304403934_p1824319472242"></a>sdk_pkg</p>
   </td>
   <td class="cellrowborder" valign="top" width="60%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0304403934_p7243144712249"><a name="zh-cn_topic_0304403934_p7243144712249"></a><a name="zh-cn_topic_0304403934_p7243144712249"></a>下载的mxManufacture包名称，如Ascend-mindxsdk-mxmanufacture_<em id="i061383054119"><a name="i061383054119"></a><a name="i061383054119"></a>{version}</em>_linux-<em id="i1055956194514"><a name="i1055956194514"></a><a name="i1055956194514"></a>{arch}</em>.run。</p>
   </td>
   </tr>
   </tbody>
   </table>


   >![输入图片说明](https://images.gitee.com/uploads/images/2021/0719/172222_3c2963f4_923381.gif "icon-note.gif") **说明：** 
   >不要遗漏命令结尾的“.“。

5. 准备数据。

   * 将 ModelArts 数据预处理之后 results 文件夹里生成的推理数据拷贝到 infer/data/input 下
   
6. 启动容器。

   **bash docker_start_infer.sh** *infer_image* *data_path*

   **表 2**  参数说明

   <table><thead align="left"><tr id="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_row156848395361"><th class="cellrowborder" valign="top" width="40%" id="mcps1.2.3.1.1"><p id="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p1168493973617"><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p1168493973617"></a><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p1168493973617"></a>参数</p>
   </th>
   <th class="cellrowborder" valign="top" width="60%" id="mcps1.2.3.1.2"><p id="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p146841239133614"><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p146841239133614"></a><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p146841239133614"></a>说明</p>
   </th>
   </tr>
   </thead>
   <tbody><tr id="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_row1568433920365"><td class="cellrowborder" valign="top" width="40%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p186850391362"><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p186850391362"></a><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p186850391362"></a><em id="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_zh-cn_topic_0304403934_i9243184713248"><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_zh-cn_topic_0304403934_i9243184713248"></a><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_zh-cn_topic_0304403934_i9243184713248"></a>infer_image</em></p>
   </td>
   <td class="cellrowborder" valign="top" width="60%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p1768593919362"><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p1768593919362"></a><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p1768593919362"></a>推理镜像名称，根据实际写入。</p>
   </td>
   </tr>
   <tr id="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_row6685193920365"><td class="cellrowborder" valign="top" width="40%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p166850393369"><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p166850393369"></a><a name="zh-cn_topic_0000001136178835_zh-cn_topic_0000001136178835_zh-cn_topic_0000001081594484_p166850393369"></a><em id="i103741421158"><a name="i103741421158"></a><a name="i103741421158"></a>data_path</em></p>
   </td>
   <td class="cellrowborder" valign="top" width="60%" headers="mcps1.2.3.1.2 "><p id="p946913518156"><a name="p946913518156"></a><a name="p946913518156"></a>数据路径。如：<span class="filepath" id="filepath12156155612149"><a name="filepath12156155612149"></a><a name="filepath12156155612149"></a>“/home/HwHiAiUser”</span>。</p>
   </td>
   </tr>
   </tbody>
   </table>

7. 进入容器。

      ```
      # 进入容器
      docker exec -it -u root npu0 bash
      # 切换工作目录
      cd /home/data/cz/gcn
      ```

## 模型转换

   1. 准备模型文件。

      * 将ModelArts训练之后导出的 results/model/**.air 模型文件放入 infer/data/model 目录下

   2. 模型转换。

      * 执行infer/convert/run.sh
      ```
      cd ./infer/convert
      # 对Cora模型进行转换
      sh run.sh cora
      # 对Citeseer模型进行转换
      sh run.sh citeseer
      ```
      执行完成后会在infer/data/model目录下生成**.om模型文件，注意此处om文件名需与pipeline中的保持一致

## mxBase推理

   1. 编译工程。

      ```
      cd ./infer/mxbase
      # 通过 vim run.sh 更改 MX_SDK_HOME 路径, MX_SDK_HO 设置为 MX_SDK 安装路径
      # 对 Cora 模型进行编译
      sh run.sh cora
      # 对Citeseer数据集进行编译
      sh run.sh citeseer
      ```
      在当前目录生成可执行文件main

   2. 运行推理服务。

      ```
      # 设置环境变量
      export MX_SDK_HOME="/home/data/cz/app/mxManufacture" # MX_SDK_HOME设置为 MX_SDK 安装路径
      export LD_LIBRARY_PATH="${MX_SDK_HOME}/lib":"${MX_SDK_HOME}/opensource/lib":"${MX_SDK_HOME}/opensource/lib64":"/usr/local/Ascend/ascend-toolkit/latest/acllib/lib64":${LD_LIBRARY_PATH}
      export GST_PLUGIN_SCANNER="${MX_SDK_HOME}/opensource/libexec/gstreamer-1.0/gst-plugin-scanner"
      export GST_PLUGIN_PATH="${MX_SDK_HOME}/opensource/lib/gstreamer-1.0":"${MX_SDK_HOME}/lib/plugins"
      
      # ./infer/mxbase 下运行推理服务
      ./main
      ```

   3. 查看推理结果。

      推理脚本会在命令行显示如下结果：
      ```
      # cora 数据集
      node_nums=2708
      class_nums=7
      ============================  Infer Result ============================
      Infer acc:0.818
      =======================================================================
      I0914 04:41:45.136170 44822 MxsmStream.cpp:688] Begin to destroy stream(gcn).
      I0914 04:41:45.136253 44822 MxsmStream.cpp:743] Send custom eos to the Stream successfully.
      I0914 04:41:45.136407 44822 MxsmStream.cpp:749] Send eos to the Stream successfully.
      I0914 04:41:45.136466 44822 MxsmStream.cpp:755] Flushes the Stream data successfully.
      
      # citeseer 数据集
      node_nums=3312
      class_nums=6
      ============================  Infer Result ============================
      Infer acc:0.713
      =======================================================================
      I0914 04:42:46.791231 45207 MxsmStream.cpp:688] Begin to destroy stream(gcn).
      I0914 04:42:46.791312 45207 MxsmStream.cpp:743] Send custom eos to the Stream successfully.
      I0914 04:42:46.791458 45207 MxsmStream.cpp:749] Send eos to the Stream successfully.
      I0914 04:42:46.791514 45207 MxsmStream.cpp:755] Flushes the Stream data successfully.
      ```

## MindX SDK推理

   1. 修改配置文件。

      1. 修改pipeline文件。

         ```
         vim infer/data/config/gcn_cora.pipeline
         vim infer/data/config/gcn_citeseer.pipeline
         ```
         如需替换模型，修改”modelPath”字段对应的模型路径

   2. 运行推理服务。

      1. 执行推理。

         ```
         cd infer/sdk
         bash run.sh [Dataset] # Dataset 在["cora", "citeseer"]中选择
         ```

      2. 查看推理结果。
         
         推理脚本会在命令行终端显示如下结果：
         ```
         # cora 数据集
         adj.txt shape : [1, 7333264]
         Send successfully!
         feature.txt shape : [1, 3880564]
         Send successfully!
         ============================  Infer Result ============================
         Pred_label  label:[3 4 4 ... 1 3 3]
         Infer acc:0.818000
         =======================================================================
         I0913 12:15:27.282696 230520 MxsmStream.cpp:720] Begin to destroy stream(gcn).
         I0913 12:15:27.282829 230520 MxsmStream.cpp:776] Send custom eos to the Stream successfully.
         I0913 12:15:27.282997 230520 MxsmStream.cpp:782] Send eos to the Stream successfully.
         I0913 12:15:27.283041 230520 MxsmStream.cpp:788] Flushes the Stream data successfully.
         
         # citeseer 数据集
         adj.txt shape : [1, 10969344]
         Send successfully!
         feature.txt shape : [1, 12264336]
         Send successfully!
         ============================  Infer Result ============================
         Pred_label  label:[3 1 5 ... 3 1 5]
         Infer acc:0.713000
         =======================================================================
         I0913 12:17:04.869657 230570 MxsmStream.cpp:720] Begin to destroy stream(gcn).
         I0913 12:17:04.869745 230570 MxsmStream.cpp:776] Send custom eos to the Stream successfully.
         I0913 12:17:04.869858 230570 MxsmStream.cpp:782] Send eos to the Stream successfully.
         I0913 12:17:04.869911 230570 MxsmStream.cpp:788] Flushes the Stream data successfully.
         ```

# 在ModelArts上应用

## 创建OBS桶

1. 创建桶。

   * 点击”创建桶“
   * ”区域“选择”华北-北京四“
   * ”存储类别“选取”标准存储“
   * ”桶ACL“选取”私有“
   * 关闭”多AZ“
   * 输入全局唯一桶名称, 例如 “S3"
   * 点击”确定“

2. 创建文件夹存放数据。

   在创建的桶中创建以下文件夹：

   * gcn：存放训练脚本、数据集、训练生成ckpt模型
   * logs：存放训练日志目录
   
3. 上传代码

   * 进入 gcn 代码文件根目录
   * 将 gcn 目录下的文件全部上传至 obs://S3/gcn 文件夹下
   

## 创建训练作业

1. 登录ModelArts。

2. 创建训练作业。

### 模型训练、评估、测试、冻结

   在 ModelArts 上使用单卡训练。

   ```
   # ==================================创建算法==========================================
   # (1) 上传你的代码和数据集到 S3 桶上
   # (2) 创建方式: 自定义脚本
   	  AI引擎：Ascend-Powered-Engine mindspore_1.3.0-cann_5.0.2-py_3.7-euler_2.8.3-aarch64
         代码目录： /S3/gcn/
         启动文件： /S3/gcn/train.py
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
   
   # ==================================创建训练作业=======================================
   # (1) 算法： 在我的算法中选择前面创建的算法
   # (2) 训练输入： '/S3/gcn/data/'
   # (3) 训练输出： '/S3/gcn/results/'
   
   # 训练 cora 数据集
   # (4) 超参：
            "dataset = 'cora'"
            "data_dir = 'obs://S3/gcn/data/'"
            "train_dir='obs://S3/gcn/results/'"
            "train_nodes_num=140"
   # 训练 citeseer 数据集
   # (4) 超参：
            "dataset = 'citeseer'"
            "data_dir = 'obs://S3/data/'"
            "train_dir='obs://S3/gcn/results/'"
            "train_nodes_num=120"
            
   # (5) 设置作业日志路径
   ```

   训练结果模型将保存在 obs://S3/gcn/results/model/ 文件夹下。您可在  /logs 文件夹下的日志文件中找到如下结果：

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

### 推理数据导出

   完成上述模型冻结操作，可以执行推理数据导出脚本，生成推理服务所需格式的测试数据。

   华为云 modelarts 相关配置内容如下：

   ```
   # ==================================创建算法==========================================
   # (1) 上传你的代码和数据集到 S3 桶上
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
   # (5) 输入数据配置:  "映射名称 = '数据来源'", "代码路径参数 = 'data_dir'"
   # (6) 输出数据配置:  "映射名称 = '模型输出'", "代码路径参数 = 'result_path'"
   # (7) 添加训练约束： 否
   
   # ==================================创建训练作业=======================================
   # (1) 算法： 在我的算法中选择前面创建的算法
   # (2) 训练输入： '/S3/gcn/results/data_mr/'
   # (3) 训练输出： '/S3/gcn/results/data/'
   
   # 导出 cora 数据集
   # (4) 超参：
            "dataset = 'cora'"
            "data_dir = 'obs://S3/gcn/results/data_mr/'"
            "test_nodes_num='1000'"
            "result_path='obs://S3/gcn/results/data/'"
   # 导出 citeseer 数据集
   # (4) 超参：
            "dataset = 'citeseer'"
            "data_dir = 'obs://S3/gcn/results/data_mr/'"
            "test_nodes_num='1000'"
            "result_path='obs://S3/gcn/results/data/'"
            
   # (5) 设置作业日志路径
   ```

   启动推理数据导出脚本，执行结束后生成推理服务所需测试数据并保存在 obs://S3/gcn/results/data/ 文件夹下，将该数据下载用于推理服务。


## 查看训练任务日志

1. 训练完成后进入logs文件夹，点击对应当次训练作业的日志文件即可。

2. logs文件夹内生成日志文件，记录模型精度评估结果。

