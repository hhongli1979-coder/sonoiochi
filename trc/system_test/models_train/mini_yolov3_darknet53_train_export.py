import sys
import numpy as np
import mindspore as M
from mindspore.ops import operations as P
from mindspore.train.serialization import export
from train_utils import saveT, setupGradPrint
import os
from mindspore import context, Tensor
import mindspore.common.dtype as mstype

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + '/official/cv/yolov3_darknet53/')

from mini_yolo import YOLOV3DarkNet53, TrainingWrapper, YoloWithLossCell

image_from_dataset = True

if image_from_dataset:
    from src.yolo_dataset import create_yolo_dataset
    from model_utils.config import config


M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

check_inf = False
n = YOLOV3DarkNet53(is_training=True)

if (image_from_dataset):
    ds, data_size = create_yolo_dataset(image_dir="/opt/share/dataset/coco2014/train2014", anno_path="/opt/share/dataset/coco2014/annotations/instances_train2014.json", is_training=True,
                                            batch_size=3, max_epoch=320,
                                            device_num=1, rank=0, config=config)

    data_loader = ds.create_dict_iterator(output_numpy=True, num_epochs=1)

    print("read data from dataset..")
    for i, data in enumerate(data_loader):
        images = data["image"]
        input_shape = images.shape[2:4]
        if(input_shape == (416,416)):
            image = Tensor.from_numpy(images)
            batch_y_true_0 = M.Tensor.from_numpy(data['bbox1'])
            batch_gt_box0 = M.Tensor.from_numpy(data['gt_box1'])
            print("batch_y_true_0.shape:", batch_y_true_0.shape)
            print("batch_gt_box0: ", batch_gt_box0.shape)
            break
else:
    image=M.Tensor.from_numpy(np.fromfile("../train_io/mini_yolov3_darknet53_input2.bin", dtype=np.float32))
    image=M.Tensor.reshape(image,(3,3,416,416))
    print("image.shape: ",image.shape)

    batch_y_true_0= M.Tensor.from_numpy(np.fromfile("../train_io/mini_yolov3_darknet53_input1.bin", dtype=np.float32))
    batch_y_true_0=M.Tensor.reshape(batch_y_true_0, (3, 13, 13, 3, 85))
    batch_gt_box0=M.Tensor.from_numpy(np.fromfile("../train_io/mini_yolov3_darknet53_input3.bin", dtype=np.float32))
    batch_gt_box0=M.Tensor.reshape(batch_gt_box0, (3,50,4))

net = YoloWithLossCell(n)
optimizer = M.nn.Momentum(net.trainable_params(),
                          0.0001, 0.9, weight_decay=0.0, use_nesterov=False)

loss_scale_value = 1.0
loss_scale = M.train.loss_scale_manager.FixedLossScaleManager(
    loss_scale_value, drop_overflow_update=False)

# build_train_network replaces TrainWrap
net = M.build_train_network(net, optimizer, loss_scale_manager=loss_scale,
                            level="O0", keep_batchnorm_fp32=True)

print("export file")
net.set_train(True)
export(net, image, batch_y_true_0, batch_gt_box0,
       file_name="mini_yolov3_darknet53_train", file_format='MINDIR')
if check_inf == True:
    export(n, image, file_name="mini_yolov3_darknet53_inf", file_format='MINDIR')
# print("finish export")
#setupGradPrint(net)

z = net(image, batch_y_true_0, batch_gt_box0)

net.set_train(False)
y2 = n(image)
# print("\ny2:",len(y2), len(y2[0]))

print("y2[0]\n", y2[0].shape, y2[0].size)
print("y2[1]\n", y2[1].shape, y2[1].size)
print("y2[2]\n", y2[2].shape, y2[2].size)
print("y2[3]\n", y2[3].shape, y2[3].size)

# save inputs\outputs files
name = "../train_io/mini_yolov3_darknet53"
if image_from_dataset:
    saveT(batch_y_true_0, name + "_input1.bin")
    saveT(M.Tensor(image.asnumpy().transpose(0, 2, 3, 1)), name + "_input2.bin")
    saveT(batch_gt_box0, name + "_input3.bin")

saveT(y2[1], name + "_output1.bin")
# print("\n", y2[1].shape)
# print(y2[1])
