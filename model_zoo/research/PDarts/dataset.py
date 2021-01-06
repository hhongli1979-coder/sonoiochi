import mindspore.dataset as ds
import os
from mindspore.common import dtype as mstype
import mindspore.dataset.transforms.c_transforms as C
import mindspore.dataset.vision.c_transforms as vision
from mindspore.dataset.vision.utils import Inter

def create_cifar10_dataset(data_dir, training=True, repeat_num=1,num_parallel_workers=5,resize_height=32,resize_width=32,batch_size=512,
                   num_samples=None, shuffle=None):
    """Data operations."""
    ds.config.set_seed(1)

    rank_size, rank_id = _get_rank_info()
    data_set = ds.Cifar10Dataset(data_dir,num_samples=num_samples, shuffle=shuffle, num_shards=rank_size, shard_id=rank_id)

    # define map operations
    random_crop_op = vision.RandomCrop((resize_height, resize_width), (4, 4, 4, 4))  # padding_mode default CONSTANT
    random_horizontal_op = vision.RandomHorizontalFlip()
    random_rotation=vision.RandomRotation(5,resample=Inter.BICUBIC)
    #resize_op = vision.Resize((resize_height, resize_width))  # interpolation default BILINEAR
    normalize_op = vision.Normalize((125.3, 123.0, 113.9), (63.0,  62.1,  66.7))
    changeswap_op = vision.HWC2CHW()
    type_cast_op = C.TypeCast(mstype.int32)

    c_trans = []
    if training:
        c_trans = [random_crop_op,random_horizontal_op,random_rotation]
    c_trans += [ normalize_op, changeswap_op]

    # apply map operations on images
    data_set = data_set.map(input_columns="label", operations=type_cast_op,num_parallel_workers=num_parallel_workers)
    data_set = data_set.map(input_columns="image", operations=c_trans,num_parallel_workers=num_parallel_workers)

    # apply repeat operations
    data_set = data_set.repeat(repeat_num)

    # apply shuffle operations
    data_set = data_set.shuffle(buffer_size=1000)
    #data_set = data_set.shuffle(buffer_size=data_set.get_dataset_size())

    # apply batch operations
    data_set = data_set.batch(batch_size=batch_size, drop_remainder=True)

    return data_set
        

def _get_rank_info():
    """
    get rank size and rank id
    """
    rank_size = int(os.environ.get("RANK_SIZE", 1))

    if rank_size > 1:
        from mindspore.communication.management import get_rank, get_group_size
        rank_size = get_group_size()
        rank_id = get_rank()
    else:
        rank_size = rank_id = None

    return rank_size, rank_id