# Mindspore-FishNet

[Mindspore](https://www.mindspore.cn/) is a deep learning framework develop by [Huawei](https://www.huawei.com/cn/?ic_medium=direct&ic_source=surlent). This is an Implementation of [FishNet](https://proceedings.neurips.cc/paper/2018/file/75fc093c0ee742f6dddaa13fff98f104-Paper.pdf). More implementation will be released soon on my [site](https://github.com/yyyzzzhao).
Tutorials about this deep learning framework is on [Mindspore](https://www.mindspore.cn/doc/programming_guide/zh-CN/master/index.html)

**In this REPO, we first rewrite the code in Mindspore framework and then implement it in Ascend platform.**

**The first time running, it may take several minutes to print loss.**

## How to reproduction

- Train the model with **One line** (use **vim config.py** to modify hyper-parameters)

`python train.py --data_url ../storage/TempImagenet/tiny_imagenet --train_url ./checkpoints`

## Screenshot of successful operation
- Loss print
<p align='center'>  
  <img src='imgs/loss_print.png' width='500'/>

