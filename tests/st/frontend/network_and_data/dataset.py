import numpy as np
import os
import logging
from mindspore.dataset import GeneratorDataset
from mindspore import dtype as mstype
import mindspore.dataset.transforms as C
import mindspore.dataset.vision as deMap

logger = logging.getLogger(__name__)

NUM_CLASSES = 5  # ['cat', 'dog', 'bird', 'fish', 'horse']


def fake_animal_generator(total_samples=1024):
    for _ in range(total_samples):
        # fake image: uint8, HWC, [224, 224, 3]
        image = np.random.randint(0, 256, size=(224, 224, 3), dtype=np.uint8)
        # fake label: int, scalar
        label = np.random.randint(0, NUM_CLASSES, dtype=np.int32)
        yield image, label


def create_animal_dataset(
    epoch_size=2,
    batch_size=32,
    step_size=1,
    resize_height=224,
    resize_width=224,
    label_dtype='FP32',
    num_samples=1024,
    shuffle_buffer=10000
):
    logger.info(f"MindSporeTest::epoch_size={epoch_size} and step_size={step_size} "
                f"param are unused (mock dataset).")

    num_shards = os.getenv('RANK_SIZE')
    shard_id = os.getenv('RANK_ID')
    num_shards = int(num_shards) if num_shards else None
    shard_id = int(shard_id) if shard_id else None

    generator = lambda: fake_animal_generator(total_samples=num_samples)
    dataset = GeneratorDataset(
        source=generator,
        column_names=["image", "label"],
        num_parallel_workers=1,
        shuffle=True,
        num_shards=num_shards,
        shard_id=shard_id
    )

    rescale_op = deMap.Rescale(rescale=1.0 / 255.0, shift=0.0)
    resize_op = deMap.Resize((resize_height, resize_width))
    vertical_flip_op = deMap.RandomVerticalFlip(prob=0.5)
    hwc2chw_op = deMap.HWC2CHW()

    if label_dtype in ['FP32', 'FP16', 'FP64']:
        onehot_op = C.OneHot(NUM_CLASSES)
        if label_dtype == 'FP32':
            type_cast_op = C.TypeCast(mstype.float32)
        elif label_dtype == 'FP16':
            type_cast_op = C.TypeCast(mstype.float16)
        elif label_dtype == 'FP64':
            type_cast_op = C.TypeCast(mstype.float64)
        dataset = dataset.map(input_columns="label", operations=onehot_op)
    elif label_dtype in ['INT32', 'INT64']:
        if label_dtype == 'INT32':
            type_cast_op = C.TypeCast(mstype.int32)
        elif label_dtype == 'INT64':
            type_cast_op = C.TypeCast(mstype.int64)
    else:
        raise ValueError(f"Unsupported label_dtype: {label_dtype}")
    dataset = dataset.map(input_columns="label", operations=type_cast_op)

    image_ops = [
        resize_op,
        vertical_flip_op,
        rescale_op,
        hwc2chw_op
    ]
    dataset = dataset.map(input_columns="image", operations=image_ops, num_parallel_workers=2)

    # === 5. Shuffle & Batch ===
    dataset = dataset.shuffle(buffer_size=min(shuffle_buffer, num_samples))
    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset.num_classes = NUM_CLASSES

    return dataset
