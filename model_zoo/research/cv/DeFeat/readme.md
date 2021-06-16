# Contents

- [DeFeat Description](#defeat-description)
- [PUDet Description](#pudet-description)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Environment Requirements](#environment-requirements)
- [Script Description](#script-description)
    - [Script and Code](#script-and-sample-code)
        - [Evaluation Process](#evaluation-process)
            - [Evaluation](#evaluation)
- [Model Description](#model-description)
    - [Performance](#performance)
        - [Inference Performance](#evaluation-performance)
- [ModelZoo Homepage](#modelzoo-homepage)

## [DeFeat Description](#contents)

The DeFeat is a distillation algorithm for object detection, which decouples the feature into foreground regions and background regions. Specifically, two levels of decoupled features will be processed for embedding useful information into the student, i.e., decoupled features from neck and decoupled proposals from classification head.

[Paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Guo_Distilling_Object_Detectors_via_Decoupled_Features_CVPR_2021_paper.pdf): Jianyuan Guo, Kai Han, Yunhe Wang, Han Wu, Xinghao Chen, Chunjing Xu, Chang Xu. Distilling Object Detectors via Decoupled Features. CVPR 2021.

## [PUDet Description](#contents)

The PUDet presents a positive-unlabeled learning based scheme to expand training data by purifying valuable images from massive unlabeled ones, where the original training data are viewed as positive data and the unlabeled images in the wild are unlabeled data. To effectively utilized these purified data, PUDet also proposes a self-distillation algorithm based on hint learning and ground truth bounded knowledge distillation.

[Paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Guo_Positive-Unlabeled_Data_Purification_in_the_Wild_for_Object_Detection_CVPR_2021_paper.pdf): Jianyuan Guo, Kai Han, Han Wu, Chao Zhang, Xinghao Chen, Chunjing Xu, Chang Xu, Yunhe Wang. Positive-Unlabeled Data Purification in the Wild for Object Detection. CVPR 2021.

## [Model architecture](#contents)

The overall network architecture of DeFeat is shown below:
![](./fig/defeat.PNG)

The overall network architecture of PUDet is shown below:
![](./fig/pudet.PNG)

## [Dataset](#contents)

Dataset used: COCO2017

Dataset size：19G
Train：118k images
Val：5k images
Annotations：241M，instances，captions，person_keypoints etc
Data format：image and json files

## [Environment Requirements](#contents)

- Hardware(GPU)
    - Prepare hardware environment with GPU.
- Framework
    - [MindSpore](https://www.mindspore.cn/install/en)
- For more information, please check the resources below:
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)

## [Script description](#contents)

### [Script and code](#contents)

```python
DeFeat
├── fig
│   ├── defeat.PNG # the illustration of DeFeat network
│   └── pudet.PNG # the illustration of PUDet network
├── readme.md # Readme
└── src
    ├── anchor_generator.py # Update the coordinate generation in mindspore
    ├── faster_rcnn_r50.py # Update func. multiclass_nms
    └── resnet50.py # Update the padding manner in mindspore
```

## [Eval process](#contents)

### Usage

After installing MindSpore via the official website, and replace the three files (i.e., ```resnet50.py```, ```faster_rcnn_r50.py```, ```anchor_generator.py```) in ```mindspore/model_zoo/official/cv/faster_rcnn/src``` with the file provided in this repository, you can start evaluation as follows:

### Evaluation

```bash
# infer example
  GPU: python eval.py --device_target="GPU" --device_id=0 --ann_file=[YOUR_COCO_PATH]/annotations/instances_val2017.json --checkpoint_path=[YOUR_CHECKPOINT_PATH]
```

> checkpoint can be downloaded at https://www.mindspore.cn/resources/hub.

### Result

## [Model Description](#contents)

### [Performance](#contents)

#### Evaluation Performance

##### DeFeat on COCO

```bash
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.373
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.598
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.409
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.198
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.420
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.505
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.306
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.477
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.500
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.287
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.556
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.652
```

##### PUDet on COCO

```bash
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.370
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.594
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.403
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.194
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.418
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.499
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.306
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.476
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.498
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.285
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.556
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.655
```

## [ModelZoo Homepage](#contents)

Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).