import os
import time
import numpy as np
import gc
import mindspore.dataset as ds
from mindspore.dataset.engine.iterators import _cleanup, _unset_iterator_cleanup, ITERATORS_LIST

import psutil

ds.config.set_enable_shared_mem(False)

from src.yolo_dataset import create_yolo_dataset
from src.config import ConfigYOLOV3DarkNet53

np.random.seed(1)

DATA_DIR = "/home/harsh/data/coco2014"
rank = 0
device_num = 1
lr_init = 0.001
epoch_size = 1
batch_size = 32
loss_scale = 1024
mindrecord_dir = DATA_DIR
# It will generate mindrecord file in args_opt.mindrecord_dir,
# and the file name is yolo.mindrecord0, 1, ... file_num.
if not os.path.isdir(mindrecord_dir):
    raise KeyError("mindrecord path is not exist.")
data_root = os.path.join(mindrecord_dir, 'train2014')
annFile = os.path.join(mindrecord_dir, 'annotations/instances_train2014.json')
# print("yolov3 mindrecord is ", mindrecord_file)
if not os.path.exists(annFile):
    print("instances_train2014 file is not exist.")
    assert False

config = ConfigYOLOV3DarkNet53()
label_smooth = 0
label_smooth_factor = 0.1
config.label_smooth = label_smooth
config.label_smooth_factor = label_smooth_factor
training_shape = [int(416), int(416)]
config.multi_scale = [training_shape]
num_samples = 256

avg_time = 0

repeat_time = 20
for repeat in range(repeat_time):
    ds, data_size = create_yolo_dataset(image_dir=data_root, anno_path=annFile, is_training=True,
                                        batch_size=batch_size, max_epoch=epoch_size,
                                        device_num=device_num, rank=rank, config=config, num_samples=num_samples)

    print("Create dataset finished!")

    per_batch_size = batch_size
    group_size = 1
    print("data_size:", data_size)
    steps_per_epoch = int(data_size / per_batch_size / group_size)
    print("steps_per_epoch:", steps_per_epoch)

    start = time.time()
    itr = ds.create_dict_iterator(output_numpy=True, num_epochs=epoch_size)
    for epoch in range(epoch_size):
        for i, data in enumerate(itr):
            pass
    finish = time.time()
    print(f"Repeat {repeat} took for {epoch_size} epoch: {finish - start}s")
    avg_time += (finish - start)
    del itr
    current_process = psutil.Process()
    children = current_process.children(recursive=True)
    for child in children:
        print('Child pid is {}'.format(child.pid))

print(f"Took on average : {avg_time/repeat_time}s for {epoch_size} epochs")

