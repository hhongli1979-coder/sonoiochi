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
from src.yolo_dataset import create_yolo_dataset
from model_utils.config import config

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

check_inf = False
n = YOLOV3DarkNet53(is_training=True)

# image=M.Tensor(np.random.normal(0., 1., (3,3,416,416)), M.float32)
# image = M.Tensor(np.random.randn(3,3,416, 416), mstype.float32)
# image = M.Tensor(np.ones((3,3,416, 416), np.float32))
ds, data_size = create_yolo_dataset(image_dir="/home/nizzan/work/datasets/coco2014/train2014", anno_path="/home/nizzan/work/datasets/coco2014/annotations/instances_train2014.json", is_training=True,
                                        batch_size=3, max_epoch=320,
                                        device_num=1, rank=0, config=config)

data_loader = ds.create_dict_iterator(output_numpy=True, num_epochs=1)

# t = n(image)

# y_true_0 = M.Tensor(np.zeros((t[0][1].shape), np.float32))
# gt_box0 = M.Tensor(np.zeros((y_true_0.shape[0],1,4), np.float32))  # (batch, #ofboxes, xywhCoord)

# y_true_1 = M.Tensor(np.zeros((t[1][1].shape), np.float32))
# gt_box1 = M.Tensor(np.zeros((y_true_1.shape[0],1,4), np.float32))

# y_true_2 = M.Tensor(np.zeros((t[2][1].shape), np.float32))
# gt_box2 = M.Tensor(np.zeros((y_true_2.shape[0],1,4), np.float32))

# y_true_0 = M.Tensor(np.ones((t[1].shape), np.float32))
# gt_box0 = M.Tensor(np.ones((3,1,4), np.float32))  # (batch, #ofboxes, xywhCoord)

# y_true_1 = M.Tensor(np.ones((t[1][1].shape), np.float32))
# gt_box1 = M.Tensor(np.ones((y_true_1.shape[0],1,4), np.float32))
# print(t[0].shape, t[1].shape, t[2].shape, t[3].shape)
# print(len(gt_box0), gt_box0.shape)
print("read data from dataset..")
for i, data in enumerate(data_loader):
    images = data["image"]
    input_shape = images.shape[2:4]
    if(input_shape == (416,416)):
        image = Tensor.from_numpy(images)
        batch_y_true_0 = M.Tensor.from_numpy(data['bbox1'])
        # batch_y_true_1 = M.Tensor.from_numpy(data['bbox2'])
        # batch_y_true_2 = M.Tensor.from_numpy(data['bbox3'])
        batch_gt_box0 = M.Tensor.from_numpy(data['gt_box1'])
        # batch_gt_box1 = M.Tensor.from_numpy(data['gt_box2'])
        # batch_gt_box2 = M.Tensor.from_numpy(data['gt_box3'])
        print("batch_y_true_0.shape:", batch_y_true_0.shape)
        print("batch_gt_box0: ", batch_gt_box0.shape)

net = YoloWithLossCell(n)
# print("after YoloWithLossCell")
optimizer = M.nn.Momentum(net.trainable_params(), 0.001, 0.9, use_nesterov=False)

loss_scale_value = 1.0
loss_scale = M.train.loss_scale_manager.FixedLossScaleManager(loss_scale_value, drop_overflow_update=False)

# build_train_network replaces TrainWrap
net = M.build_train_network(net, optimizer, loss_scale_manager=loss_scale,
                                          level="O0", keep_batchnorm_fp32=False)
# net = TrainingWrapper(net, optimizer)
# print(net)

# loss = net(image, y_true_0, y_true_1, y_true_2, gt_box0, gt_box1, gt_box2)
# print("before export")
# export(net, image, y_true_0, y_true_1, y_true_2, gt_box0, gt_box1, gt_box2, file_name="yolov3_darknet53_train", file_format='MINDIR')
# export(net, image, y_true_0, y_true_1, gt_box0, gt_box1, file_name="yolov3_darknet53_train", file_format='MINDIR')
print("export file")
export(net, image, batch_y_true_0, batch_gt_box0, file_name="mini_yolov3_darknet53_train", file_format='MINDIR')
if check_inf==True:
    export(n, image, file_name="mini_yolov3_darknet53_inf", file_format='MINDIR')
# print("finish export")
setupGradPrint(net)

n.set_train(False)
y = n(image)
# print("\ny:", len(y), len(y[0]))
# print(n.feature)

n.set_train(True)
for i in range(epoch_num):
    z = net(image, batch_y_true_0, batch_gt_box0)
    # z = net(image, y_true_0, y_true_1, gt_box0, gt_box1)
    # print("\nz:", z.shape)

n.set_train(False)
y2 = n(image)
print("\ny2:",len(y2), len(y2[0]))
# print(y2[0][0].shape, y2[1][0].shape) #, y2[0][2].shape, y2[0][3].shape)

# print("y[2][2] 399:", y[2][2])

# print("\n\ny[2][3] 390:", y[2][3])
print("y2[0]\n",y2[0].shape, y2[0].size)
print("y2[1]\n",y2[1].shape, y2[1].size)
print("y2[2]\n",y2[2].shape, y2[2].size)
print("y2[3]\n",y2[3].shape, y2[3].size)

# save inputs\outputs files
if True:
    name = "../train_io/mini_yolov3_darknet53"
    # saveT(y_true_1, name + "_input1.bin")
    saveT(batch_y_true_0, name + "_input2.bin")
    saveT(image, name + "_input1.bin")
    # saveT(gt_box1, name + "_input3.bin")
    saveT(batch_gt_box0, name + "_input3.bin")

    # ["868"], ["859"], ["826"],["1152"] ["1143"] ["1110"]
    # saveT(y2[1][2], name + "_output1.bin") #868
    # saveT(y2[1][3], name + "_output2.bin") #859
    # saveT(y2[1][1], name + "_output3.bin") #826
    # saveT(y2[0][2], name + "_output4.bin") #1152
    # saveT(y2[0][3], name + "_output5.bin") #1143
    # saveT(y2[0][1], name + "_output6.bin") #1110  
    # saveT(y2[2], name + "_output1.bin")
    # saveT(y2[3], name + "_output2.bin")
    saveT(y2[1], name + "_output1.bin")
    print("\n", y2[1].shape)
    print(y2[1])