"""
Data operations, will be used in train.py and eval.py
"""

import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as CV
import mindspore.dataset.transforms.c_transforms as C
from mindspore.common import dtype as mstype
from config import imagenetCfg


def GetImageNetDataset(data_path, training, repeat_num=1):
    """
    create a train or eval imagenet2012 dataset for squeezeNet
    """

    imageNet_ds = ds.ImageFolderDataset(data_path, num_parallel_workers=8, decode=True)

    resize_height = 224
    resize_width = 224
    rescale = 1.0 / 255.0
    shift = 0.0

    # define map operations
    random_horizontal_op = CV.RandomHorizontalFlip()
    crop_op = CV.RandomResizedCrop(224)
    resize_op = CV.Resize(256)
    random_crop_op = CV.CenterCrop(224)
    rescale_op = CV.Rescale(rescale, shift)
    normalize_op = CV.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    changeswap_op = CV.HWC2CHW()
    type_cast_op = C.TypeCast(mstype.int32)

    if training:
        c_trans = [crop_op, random_horizontal_op, rescale_op, normalize_op, changeswap_op]
    else:
        c_trans = [resize_op, random_crop_op, rescale_op, normalize_op, changeswap_op]

    # apply map operations on images
    imageNet_ds = imageNet_ds.map(operations=type_cast_op, input_columns=["label"])
    imageNet_ds = imageNet_ds.map(operations=c_trans, input_columns=["image"])

    # apply batch operations
    imageNet_ds = imageNet_ds.batch(batch_size=imagenetCfg['batch_size'], drop_remainder=True)

    # apply repeat operations
    imageNet_ds = imageNet_ds.repeat(repeat_num)

    return imageNet_ds
