# Contents

- [Pix2Pix Description](#pix2pix-description)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Features](#features)
- [Environment Requirements](#environment-requirements)
- [Quick Start](#quick-start)    
- [Script Description](#script-description)
    - [Script and Sample Code](#script-and-sample-code)
    - [Script Parameters](#script-parameters)
    - [Training Process](#training-process)
        - [Training](#training)
        - [Distributed Training](#distributed-training)  
    - [Evaluation Process](#evaluation-process)
        - [Evaluation](#evaluation)
- [Model Description](#model-description)
    - [Performance](#performance)  
        - [Evaluation Performance](#evaluation-performance)
        - [Inference Performance](#evaluation-performance)
- [ModelZoo Homepage](#modelzoo-homepage)


# [Pix2Pix Description](#contents)

Pix2Pix出自于论文“Image-to-Image Translation with Conditional Adversarial Networks”，基于条件GAN来实现从输入图像的像素到输出图像像素的映射（图像转换），实现了一个“图像到图像转换”的通用框架。  
[Paper](https://arxiv.org/abs/1611.07004): Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, Alexei A. Efros. "Image-to-Image Translation with Conditional Adversarial Networks." *Proceedings of the IEEE conference on computer vision and pattern recognition*. 2017.


# [Model Architecture](#contents)
Pix2Pix的网络架构包括生成器G和判别器D。生成器使用了“U-Net”结构，判别器使用了卷积“PatchGAN”分类器。    
- U-Net中的Skip Connections将其与标准的编码器-解码器架构区分开来。U-Net在第i层和第n−i层之间添加Skip Connections，其中n是网络的总层数。每条Skip Connections将第i层和第n−i层的特征通道连接在一起。使用skip connection结构将下采样层与上采样层相连，使得下采样层提取到的特征可以直接传递到上采样层，这使得U-net网络的像素定位更加准确，分割精度更高。  
- PatchGAN 将图像分成多个（N×N）patch，然后判断每个patch的“真与假”，将一张图片所有patch的结果取平均值作为最终的判别器输出，而不是判断整个图像 的“真与假”。  



# [Dataset](#contents)
Note that you can run the scripts based on the dataset mentioned in original paper or widely used in relevant domain/network architecture. In the following sections, we will introduce how to run the scripts using the related dataset below.

Dataset used: [cityscapes](<https://people.eecs.berkeley.edu/~tinghuiz/projects/pix2pix/datasets/cityscapes.tar.gz>) 

- Dataset size：3,475 256*256 colorful images
  - train：90.1M，2,975 images  
  - val：15.6M，500 images 
  - paired_val: 58.2M, 500 images
  - ori_val: 47.3M, 500 images
  - Note:
    - 其中train为训练的数据，val为验证的数据，这两个文件夹的数据用于train 
    - paired_val用于eval，和val的区别在于文件名字和原始的cityscapes数据集中文件名字相同（以上三个文件夹下的图片都是把gtFine和leftImg8bit中的文件拼接而成）
    - ori_val为验证数据集中只含有leftImg8bit的数据，用于caffe的输入来验证groundtruth的分类精度

- Data format：binary files
  - Note：Data will be processed in src/dataset.py


# [Features](#contents)

To be added.


# [Environment Requirements](#contents)

- Hardware（GPU）
  - Prepare hardware environment with GPU processor. 
- Framework
  - [MindSpore](https://www.mindspore.cn/install/en)
  - [Caffe](http://caffe.berkeleyvision.org/installation.html) ：用于验证生成图片的分类精度
- For more information, please check the resources below：
  - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
  - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)



# [Quick Start](#contents)

After installing MindSpore via the official website, you can start training and evaluation as follows: 

- running on GPU

  ```python
  # run training example
  sh scripts/run_train_gpu.sh 0 cityscapes
  
  # run evaluation example
  sh scripts/run_eval_gpu.sh [CHECKPOINT_PATH] cityscapes
  ```

# [Script Description](#contents)

## [Script and Sample Code](#contents)

```
├── model_zoo
    ├── README.md                          // descriptions about all the models
    ├── pix2pix        
        ├── README.md                    // descriptions about pix2pix
        ├── scripts 
        │   ├──run_train_gpu.sh         // shell script for training on GPU
        │   ├──run_eval_gpu.sh          // shell script for inference on GPU
        ├── src 
        │   ├──dataset.py             // creating dataset
        │   ├──pix2pix.py            // pix2pix architecture
        │   ├──config.py            // parameter configuration 
        │   ├──loss.py              // loss function
        ├── train.py               // training script 
        ├── eval.py               //  evaluation script 
```

## [Script Parameters](#contents)

Parameters for both training and evaluation can be set in config.py

- config for Pix2Pix, Cityscapes dataset

  ```python
  'pre_trained': 'False'    # whether training based on the pre-trained model
  'lr_rate': 0.0002         # initial learning rate
  'beta1': 0.5              # The exponential decay rate for the 1st moment estimates
  'beta2': 0.999            # The exponential decay rate for the 2nd moment estimates
  'batch_size': 1           # training batch size
  'epoch_size': 50          # total training epochs
  'image_height': 256       # image height used as input to the model
  'image_width': 256        # image width used as input to the model
  'data_path': './cityscapes'  # absolute full path to the train and evaluation datasets
  'device_target': 'GPU'       # device running the program
  'device_id': 0               # device ID used to train or evaluate the dataset. 
  'gen_checkpoint_path': './gen_pix2pix_cityscapes.ckpt'  # the absolute full path to save the generator checkpoint file
  'dis_checkpoint_path': './dis_pix2pix_cityscapes.ckpt'  # the absolute full path to save the discriminator checkpoint file

  ```



For more configuration details, please refer the script `config.py`.

## [Training Process](#contents)

### Training 


- running on GPU

  ```
  sh scripts/run_train_gpu.sh 0 cityscapes 
  ```
  
  After training, you'll get some checkpoint files under the folder `./train/` by default. And you can view the results through the file `./train/train.log`.


## [Evaluation Process](#contents)

### Evaluation

- evaluation on Cityscapes dataset when running on GPU

  Before running the command below, please check the checkpoint path used for evaluation. 
  
  ```
  sh scripts/run_eval_gpu.sh ./train/gen_50.ckpt cityscapes
  ```
  
  运行完之后，在../eval/目录下会产生由gen_50.ckpt生成的图片（文件名字的后缀为_leftImg8bit.png）
  然后下载官方的Pix2Pix的[pytorch版本](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)  
  装好caffe的环境，下载好caffe的model之后，运行如下命令：  
  python ./scripts/eval_cityscapes/evaluate.py --cityscapes_dir ~/pytorch-CycleGAN-and-pix2pix/datasets/ori_cityscapes --result_dir ../eval --output_dir test_accuracy_eval  
  其中，--cityscapes是最原始的cityscapes的数据集，--result-dir是我们上一步生成的图片的目录, --output_dir是测试的分类精度结果的路径，测试的精度结果如下：
   
  ```
  Mean pixel accuracy: 0.776869
  Mean class accuracy: 0.253746
  Mean class IoU: 0.207784

  ``` 


# [Model Description](#contents)
## [Performance](#contents)

### Evaluation Performance 

#### Pix2Pix on Cityscapes
| Parameters                 | GPU                    |
| -------------------------- | ---------------------- |
| Model Version              | Pix2Pix                |
| Resource                   | NV 2080 Ti             |
| uploaded Date              | 11/15/2020 (month/day/year) |
| MindSpore Version          | 1.0.0                  |
| Dataset                    | Cityscapes             |
| Training Parameters        | epoch=50, steps=2975, batch_size=1, lr=0.0002|
| Optimizer                  | Adam               |
| Loss Function              | SigmoidCrossEntropyWithLogits + L1Loss  |
| outputs                    | image            |
| Loss                       | G loss: 13.993787，D loss: 0.297214      |
| Speed                      | 1pc: 30 ms/step;       |
| Total time                 | 1pc: 90 mins;          | 
| Checkpoint for Fine tuning | generator：207.64M，discriminator：10.57M
| Scripts                    |



### Inference Performance

#### Pix2Pix on Cityscapes
| Parameters                 | GPU                    |
| -------------------------- | ---------------------- |
| Model Version              | Pix2Pix                |
| Resource                   | NV 2080 Ti             |
| uploaded Date              | 11/15/2020 (month/day/year) |
| MindSpore Version          | 1.0.0                  |
| Dataset                    | Cityscapes             |
| batch_size                 |  1                     |
| caffe model                |fcn-8s-cityscapes.caffemodel|
| outputs                    | probability            |
| Accuracy                   | Per-pixel acc: 78%     |


# [ModelZoo Homepage](#contents)  
 Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).  