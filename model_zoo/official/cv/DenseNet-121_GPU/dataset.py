#import mindspore.dataset as ds
import mindspore.dataset.engine as de
import os
from mindspore.common import dtype as mstype
import mindspore.dataset.transforms.c_transforms as C
import mindspore.dataset.vision.c_transforms as vision


def create_imagenet_dataset(dataset_path, do_train, repeat_size=1, batch_size=32, img_size=299):
    """
    Create a train or eval dataset.

    Args:
        dataset_path (str): The path of dataset.
        do_train (bool): Whether dataset is used for train or eval.
        repeat_num (int): The repeat times of dataset. Default: 1.
        batch_size (int): The batch size of dataset. Default: 32.

    Returns:
        Dataset.
    """

    if do_train:
        dataset_path = os.path.join(dataset_path, 'train')
        do_shuffle = True
    else:
        dataset_path = os.path.join(dataset_path, 'val')
        do_shuffle = False

#    dataset = ds.ImageFolderDataset(dataset_path, decode=True, num_parallel_workers=4, shuffle=do_shuffle)
    dataset = de.ImageFolderDataset(
        dataset_path, decode=True, num_parallel_workers=4, shuffle=do_shuffle)

    buffer_size = 50

    # define map operations
#    random_horizontal_flip_op = vision.RandomHorizontalFlip(0.5)
#    resize_op = vision.Resize(img_size+int(img_size/6))
#    centercrop_op = vision.CenterCrop(img_size)
#    random_crop_op = vision.RandomCrop(img_size)
#    color_adj_op = vision.RandomColorAdjust(0.125, 0.5, 0.5, 0.2)
#    random_rot_op = vision.RandomRotation(45)
#    normalize_op = vision.Normalize([123.6, 116.3, 103.5], [58.4, 57.1, 57.4])
#    change_swap_op = vision.HWC2CHW()
#
#    if do_train:
#        trans = [random_horizontal_flip_op, random_rot_op, resize_op,
#                 random_crop_op, color_adj_op, normalize_op, change_swap_op]
#    else:
#        trans = [resize_op, centercrop_op, normalize_op, change_swap_op]

    random_resize_crop = vision.RandomResizedCrop(img_size)
    color_adj_op = vision.RandomColorAdjust(0.4, 0.4, 0.4)
    normalize_op = vision.Normalize(
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    random_horizontal_flip_op = vision.RandomHorizontalFlip(0.5)
    resize_op = vision.Resize(
        256 if img_size == 224 else img_size+int(img_size/6))
    centercrop_op = vision.CenterCrop(img_size)
    change_swap_op = vision.HWC2CHW()

    if do_train:
        trans = [random_resize_crop, color_adj_op, normalize_op,
                 random_horizontal_flip_op, change_swap_op]
    else:
        trans = [resize_op, normalize_op, centercrop_op, change_swap_op]

#    random_resize_crop=vision.RandomResizedCrop(img_size)
#    color_adj_op=vision.RandomColorAdjust(0.125, 0.5, 0.5, 0.2)
#    normalize_op=vision.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225])
#    random_horizontal_flip_op = vision.RandomHorizontalFlip(0.5)
#    random_rot_op = vision.RandomRotation(45)
#    resize_op=vision.Resize(256 if img_size==224 else img_size+int(img_size/6))
#    centercrop_op=vision.CenterCrop(img_size)
#    change_swap_op = vision.HWC2CHW()
#
#    if do_train:
#        trans = [random_resize_crop, color_adj_op, normalize_op,random_horizontal_flip_op, random_rot_op, change_swap_op]
#    else:
#        trans = [resize_op, normalize_op, centercrop_op, change_swap_op]

    type_cast_op = C.TypeCast(mstype.int32)

    dataset = dataset.map(input_columns="label", operations=type_cast_op)
    dataset = dataset.map(input_columns="image", operations=trans)

    # apply shuffle operations
    dataset = dataset.shuffle(buffer_size=buffer_size)

    # apply batch operations
    dataset = dataset.batch(batch_size, drop_remainder=True)

    # apply dataset repeat operation
    dataset = dataset.repeat(repeat_size)

    return dataset
