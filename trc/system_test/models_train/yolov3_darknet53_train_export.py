import sys
import numpy as np
import mindspore as M
from mindspore.ops import operations as P
from mindspore.train.serialization import export #, load_checkpoint
from train_utils import saveT, setupGradPrint
import os
from mindspore import context, Tensor

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + '/official/cv/yolov3_darknet53/')

from src.yolo import YOLOV3DarkNet53, TrainingWrapper, YoloWithLossCell
from src.yolo_dataset import create_yolo_dataset
from model_utils.config import config


M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

check_inf = False
n = YOLOV3DarkNet53(is_training=True)
# load_checkpoint()
# print("after YOLOV3DarkNet53")

if 0:
    image = M.Tensor(np.ones((3,3,416, 416), np.float32))
    t = n(image)
# print("after t run")
# t[0] = grid, prediction, box_xy, box_wh
# grid = t[0][0]

# prediction : origin output from yolo
# prediction = t[0][1]
# # pred_xy: (sigmoid(xy)+grid)/grid_size
# pred_xy = t[0][2]
# # pred_wh: (exp(wh)*anchors)/input_shape
# pred_wh =  t[0][3]
# y_true : after normalize
# gt_box: [batch, maxboxes, xyhw] after normalize
# print(len(t))
# print(t[0][0])

    batch_y_true_0 = M.Tensor(np.zeros((t[0][1].shape), np.float32))
    batch_gt_box0 = M.Tensor(np.zeros((batch_y_true_0.shape[0],1,4), np.float32))  # (batch, #ofboxes, xywhCoord)

    batch_y_true_1 = M.Tensor(np.zeros((t[1][1].shape), np.float32))
    batch_gt_box1 = M.Tensor(np.zeros((batch_y_true_1.shape[0],1,4), np.float32))

    batch_y_true_2 = M.Tensor(np.zeros((t[2][1].shape), np.float32))
    batch_gt_box2 = M.Tensor(np.zeros((batch_y_true_2.shape[0],1,4), np.float32))
else:
    
    ds, data_size = create_yolo_dataset(image_dir="/home/nizzan/work/datasets/coco2014/train2014", anno_path="/home/nizzan/work/datasets/coco2014/annotations/instances_train2014.json", is_training=True,
                                        batch_size=3, max_epoch=20,
                                        device_num=1, rank=0, config=config)

    data_loader = ds.create_dict_iterator(output_numpy=True, num_epochs=1)
    
    for i, data in enumerate(data_loader):
        images = data["image"]
        input_shape = images.shape[2:4]
        if(input_shape == (416,416)):
            image = Tensor.from_numpy(images)
            batch_y_true_0 = M.Tensor.from_numpy(data['bbox1'])
            batch_y_true_1 = M.Tensor.from_numpy(data['bbox2'])
            batch_y_true_2 = M.Tensor.from_numpy(data['bbox3'])
            batch_gt_box0 = M.Tensor.from_numpy(data['gt_box1'])
            batch_gt_box1 = M.Tensor.from_numpy(data['gt_box2'])
            batch_gt_box2 = M.Tensor.from_numpy(data['gt_box3'])
            print("images.shape: ", images.shape, image.shape, " ", input_shape)
            print("batch_y_true_0.shape:", batch_y_true_0.shape)
            print("batch_y_true_1.shape:", batch_y_true_1.shape)
            print("batch_y_true_2.shape:", batch_y_true_2.shape)
            print("batch_gt_box0: ", batch_gt_box0.shape)
            print("batch_gt_box1: ", batch_gt_box1.shape)
            print("batch_gt_box2: ", batch_gt_box2.shape)
            break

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

# export(net, image, y_true_0, y_true_1, y_true_2, gt_box0, gt_box1, gt_box2, file_name="yolov3_darknet53_train", file_format='MINDIR')
export(net, image, batch_y_true_0, batch_y_true_1, batch_y_true_2, batch_gt_box0, batch_gt_box1,
                       batch_gt_box2, file_name="yolov3_darknet53_train", file_format='MINDIR')
print("finish export")
if check_inf==True:
    export(n, image, file_name="yolov3_darknet53_inf", file_format='MINDIR')

# setupGradPrint(net)
n.set_train(False)
y = n(image)
# print("\ny:", len(y), len(y[0]))
# print(n.feature)

n.set_train(True)
for i in range(epoch_num):
    z = net(image, batch_y_true_0, batch_y_true_1, batch_y_true_2, batch_gt_box0, batch_gt_box1, batch_gt_box2)
    # print("\nz:", z.shape)

n.set_train(False)
y2 = n(image)
# nett = YoloWithLossCell(n)

# setupGradPrint(nett)
# print("\ny2:",len(y2), len(y2[0]))
# print(y2[0][0].shape, y2[0][1].shape, y2[0][2].shape, y2[0][3].shape)
print("\nsizes: \n")
# print("image:", (image.shape))
# print("\n t[2][1]",(t[2][1].shape))
# print("\n t[1][1]",(t[1][1].shape))
# print("\n t[0][1]",(t[0][1].shape))
# print("\n\n\n\n", (t[2][1]))
# print("\n\n\n\n")

print("\ny2[0][0] shape: ", y2[0][0].shape, y2[0][0].size) 
print("\ny2[0][1] shape: ", y2[0][1].shape, y2[0][1].size) 
print("\ny2[0][2] shape: ", y2[0][2].shape, y2[0][2].size) 
print("\ny2[0][3] shape: ", y2[0][3].shape, y2[0][3].size) 
print("\ny2[1][0] shape: ", y2[1][3].shape, y2[1][3].size) 
print("\ny2[1][1] shape: ", y2[1][1].shape, y2[1][1].size) 
print("\ny2[1][2] shape: ", y2[1][2].shape, y2[1][2].size) 
print("\ny2[1][3] shape: ", y2[1][3].shape, y2[1][3].size) 
print("\ny2[2][0] shape: ", y2[2][0].shape, y2[2][0].size) 
print("\ny2[2][1] shape: ", y2[2][1].shape, y2[2][1].size) 
print("\ny2[2][2] shape: ", y2[2][2].shape, y2[2][2].size) 
print("\ny2[2][3] shape: ", y2[2][3].shape, y2[2][3].size) 

print("\ny2[2][1] : ", y2[2][1])
# print("y[2][2] 399:", y[2][2])

# print("\n\ny[2][3] 390:", y[2][3])

# save inputs\outputs files
name = "../train_io/yolov3_darknet53"
# inf input
if check_inf==True:
    saveT(image, name + "_input1.bin")
    saveT(t[2][2], name + "_output1.bin")
    saveT(t[2][3], name + "_output2.bin")
    saveT(t[1][3], name + "_output3.bin")
    saveT(t[1][2], name + "_output4.bin")
    saveT(t[0][3], name + "_output5.bin")
    saveT(t[0][2], name + "_output6.bin")
    saveT(t[2][1], name + "_output7.bin")
    saveT(t[1][1], name + "_output8.bin")
    saveT(t[0][1], name + "_output9.bin")
else:
    saveT(image, name + "_input2.bin")
    # saveT(t[2][1], name + "_input2.bin")
    saveT(batch_y_true_2, name + "_input1.bin")
    saveT(batch_gt_box2, name + "_input3.bin")
    # saveT(t[1][1], name + "_input4.bin")
    saveT(batch_y_true_1, name + "_input4.bin")
    saveT(batch_gt_box1, name + "_input5.bin")
    # saveT(t[0][1], name + "_input6.bin")
    saveT(batch_y_true_0, name + "_input6.bin")
    saveT(batch_gt_box0, name + "_input7.bin")
    
    # 399,355,587,390,543,775,578,766,731
    saveT(y2[2][1], name + "_output1.bin")
    saveT(y2[1][1], name + "_output2.bin") #355
    # saveT(y2[2][2], name + "_output2.bin") #399
    # saveT(y2[1][2], name + "_output3.bin") #587
    # saveT(y2[2][3], name + "_output4.bin") #390

    # saveT(y2[1][1], name + "_output5.bin") #543
    # saveT(y2[0][2], name + "_output6.bin") #775

    # saveT(y2[1][3], name + "_output7.bin") #578
    # saveT(y2[0][3], name + "_output8.bin") #766
    # saveT(y2[0][1], name + "_output9.bin") #731
    saveT(y2[0][1], name + "_output3.bin")
    


