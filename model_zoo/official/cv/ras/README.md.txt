#目录
<!-- TOC --> 
- [目录](#目录)
- [RAS描述](#RAS描述)
- [数据集](#数据集)
- [环境要求](#环境要求)
- [快速入门](#快速入门)
    -[本地Ascend服务器训练](#本地Ascend服务器训练)
    -[ModelArts运行](#ModelArts运行)
- [脚本说明](#脚本说明)
- [模型参数](#模型参数)
- [ModelZoo主页](#modelzool主页)


<! --/TOC -->

#RAS描述
首先，该模型提出了两种初始预测策略，一种是新设计的多尺度上下文模块，另一种是结合手工制作的显著性先验。
其次，利用残差学习逐步细化，只学习各边输出中的残差，这可以在较少的卷积参数下实现，从而获得较高的紧凑性和效率。
最后，进一步设计了一种新的自上而下的反向注意块来指导上述侧输出残差学习。具体来说，利用当前预测的显著区域来去除其侧输出特征，从而可以有效地从这些未删除的区域中学习到缺失的目标部分和细节，从而实现检测更完整和更高的精度

[论文] Shunhan Chen,Xiuli Tan,Ben Wang,Huchuan Lu,Senior Member,IEEE,Xuelong Hu,and Yun Fu,Fellow,IEEE. Reverse Attention-Based Residual Network
    for Salient Object Detection.


#数据集
使用数据集：
    -训练集：
        - DUTS-Train  共21106 张图片
                      image 10553张
                      ground truth 10533张
        注：数据集在src/dataset_train.py中处理

    -测试集：
        - DUTS-Test   共10218 张图片
                      images 5109张
                      ground truth 5109张

        - ECSSD       共2000张图片
                      images 1000张
                      ground truth 1000张

        - DUT-OMRON   共10336张图片
                      images 5168张
                      ground truth 5168张
        
        - HKU-IS      共8894张图片
                      images 4447张
                      ground truth 4447张
        注：数据集在src/dataset_test.py中处理


#环境要求
- 硬件
    使用Ascend处理器来搭建硬件
- 框架
    [MindSpore](https://www.mindspore.cn/install/en

- 如需查看详情，请参见如下资源：
    - [MindSpore教程](https://www.mindspore.cn/tutorials/zh-CN/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/docs/api/zh-CN/master/index.html)

# 快速入门

通过官方网站安装MindSpore后，您可以按照如下步骤进行训练和评估：

# 本地Ascend服务器训练： 
   - 直接使用python3在终端进行运行 ：

     如：python3 -u train.py --is_modelarts NO --distribution_flag NO --device_target Ascend --device_id 5 --lr 0.00005 --data_url '' --pretrained_model '' --train_url ''> output.log 2>&1 & 
         is_modelarts 为是否在modelarts运行
         distribution_flag 为是否分布式训练
         device_target 为硬件环境(默认为Ascend) 
         device_id 为硬件环境中的芯片ID
         lr 为学习率
         data_url 为训练数据路径
         pretrained_model 为resnet50预训练模型路径
         train_url 为输出的ckpt保存路径
    - bash运行
        bash script/run.sh 0 device_id lr data_url pretrained_model train_url 

测试： 
    python3 -u eval.py --is_modelarts NO --device_target Ascend --device_id 5 --cp_number xxx --data_url xxx --model_path xxx --pre_model xxx 
        cp_number 为训练保存的ckpt文件编号
        data_url  为推理数据路径
        model_path 为训练保存的ckpt路径
        pre_model 为网络resnet50预训练模型路径


# ModelArts运行
    -训练： 
        1.建立桶，例如S1，在桶中建立文件夹:code,dataset(建立文件夹train,test),premodel,models,log,results,test_log 
        2.将代码src,train,eval,export上传至S1://code中，将数据传入dataset中，预训练模型传入premodel中
        3.创建作业
        4.输入参数data_url为S1://dataset/train/   train_url为:S2://models   
            is_modelarts = YES 
            device_target = Ascend 
            pretrained_model = S1://premodel/ 
            log输出为S1://log/ 
        5.提交作业等待运行
    -推理：
        1.创建作业
        2.输入参数 data_url=S1://dataset/test/  train_url = S2://results 
            is_modelarts = YES 
            pre_model = S1://premodel/ 
            model_path = S1://models/
            输出log为S1://test_log/ 


# 脚本说明

```
├── RAS                          
    ├── ras 
        ├── README.md                    // ras相关说明
        ├── scripts
        │   |--run.sh                  // 训练启动脚本
        |   |--rank_8p.json            // 8卡的json文件
        |   |--rank_4p.json            // 4卡的json文件
        |   |--rank_2p.json            // 2卡的json文件
        ├── src
        │   ├--dataset_train.py        // 创建训练数据集
        |   |--dataset_test.py        //创建测试数据集
        │   |--model.py             //  RAS主体架构
        │   |--resnet50.py            // boneback网络
        |   |--loss.py               //loss函数
        |   |--TrainOneStepMyself.py //自定义训练过程，参数更新
        ├── train.py               // 训练脚本
        ├── eval.py               // 评估脚本
        ├── export.py            // 将checkpoint文件导出到air/mindir
```

#网络参数
    'epoch'：35                          //训练epoch数
    'learning_rate' : 0.00005           //训练学习率
    'batchsize' : 10                    //训练时batch大小
    'image_height' : 352                //训练图片的高度
    'image_width'  : 352                //训练图片的宽度
    'gt_height'  : 352                  //训练ground truth图片高度
    'gt_width'   : 352                  //训练ground truth图片宽度
    ‘print_flag' : 20                   //训练时每print_flag个step输出一次loss
    ’device_id'  : 5                   //训练时硬件的ID
    ’data_url'   : xxx                 //数据路径 
    ‘pretrained_model':xxx             //resnet50预训练模型路径 在eval该参数为"pre_model"
              


 
# ModelZoo主页  

 请浏览官网[主页](https://gitee.com/mindspore/models)。
