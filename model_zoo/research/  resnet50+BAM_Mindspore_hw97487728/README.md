# Mindspore-RESNET50+BAM

[Mindspore](https://www.mindspore.cn/) is a deep learning framework develop by [Huawei](https://www.huawei.com/cn/?ic_medium=direct&ic_source=surlent). This is an Implementation of [RESNET50+BAM](https://openaccess.thecvf.com/content_ECCV_2018/html/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.html). More implementation will be released soon on my [site](https://github.com/yyyzzzhao).
Tutorials about this deep learning framework is on [Mindspore](https://www.mindspore.cn/doc/programming_guide/zh-CN/master/index.html)

**In this REPO, we first rewrite the code in Mindspore framework and then implement it in Ascend platform.**

## How to reproduction

- Train the model with **One line** (use **vim config.py** to modify hyper-parameters)

`python train.py --data_url ../storage/TempImagenet/tiny_imagenet --train_url ./checkpoint`

## Screenshot of successful operation
- Loss print
<p align='center'>  
  <img src='imgs/temp.png' width='500'/>

