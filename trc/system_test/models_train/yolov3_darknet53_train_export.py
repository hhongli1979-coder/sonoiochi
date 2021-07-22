import sys
import numpy as np
import mindspore as M
from mindspore.ops import operations as P
from mindspore.train.serialization import export, load_checkpoint, load_param_into_net
from train_utils import saveT, setupGradPrint
import os
from mindspore import context, Tensor

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + '/official/cv/yolov3_darknet53/')

from src.yolo import YOLOV3DarkNet53, TrainingWrapper, YoloWithLossCell

# If you are running yolo for the first time, change this to true 
# Reading fro dataset requires a docker with cv2 & pycoco (can be found in mindspore_build:210712) 
image_from_dataset = False

if image_from_dataset:
    from src.yolo_dataset import create_yolo_dataset
    from model_utils.config import config


M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

check_inf=True
is_training=True

if check_inf:
    is_training=False

n = YOLOV3DarkNet53(is_training=is_training) #is_training

if check_inf==True:
    
    ckpt_file= model_zoo_path + 'official/cv/yolov3_darknet53/backbone_darknet53.ckpt'
    # print("ckpt file: ", ckpt_file)
    param_dict = load_checkpoint(ckpt_file)
    load_param_into_net(n, param_dict)

    image = M.Tensor(np.zeros((3,3,416, 416), np.float32))
    
    n.set_train(False)
    t = n(image)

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


    batch_y_true_0 = M.Tensor(np.zeros((t[0][1].shape), np.float32))
    batch_gt_box0 = M.Tensor(np.zeros((batch_y_true_0.shape[0],1,4), np.float32))  # (batch, #ofboxes, xywhCoord)

    batch_y_true_1 = M.Tensor(np.zeros((t[1][1].shape), np.float32))
    batch_gt_box1 = M.Tensor(np.zeros((batch_y_true_1.shape[0],1,4), np.float32))

    batch_y_true_2 = M.Tensor(np.zeros((t[2][1].shape), np.float32))
    batch_gt_box2 = M.Tensor(np.zeros((batch_y_true_2.shape[0],1,4), np.float32))
else:
    if (image_from_dataset):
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
    else:
        image=M.Tensor.from_numpy(np.fromfile("../train_io/yolov3_darknet53_input2.bin", dtype=np.float32))
        image=M.Tensor.reshape(image,(3,3,416,416))
        print("image.shape: ",image.shape)

        batch_y_true_0= M.Tensor.from_numpy(np.fromfile("../train_io/yolov3_darknet53_input6.bin", dtype=np.float32))
        batch_y_true_0=M.Tensor.reshape(batch_y_true_0, (3, 13, 13, 3, 85))
        batch_gt_box0=M.Tensor.from_numpy(np.fromfile("../train_io/yolov3_darknet53_input7.bin", dtype=np.float32))
        batch_gt_box0=M.Tensor.reshape(batch_gt_box0, (3,50,4))
        
        batch_y_true_1=M.Tensor.from_numpy(np.fromfile("../train_io/yolov3_darknet53_input4.bin", dtype=np.float32))
        batch_y_true_1=M.Tensor.reshape(batch_y_true_1, (3, 26, 26, 3, 85))
        batch_gt_box1=M.Tensor.from_numpy(np.fromfile("../train_io/yolov3_darknet53_input5.bin", dtype=np.float32))
        batch_gt_box1=M.Tensor.reshape(batch_gt_box1, (3,50,4))
        
        batch_y_true_2=M.Tensor.from_numpy(np.fromfile("../train_io/yolov3_darknet53_input1.bin", dtype=np.float32))
        batch_y_true_2=M.Tensor.reshape(batch_y_true_2, (3, 52, 52, 3, 85))
        batch_gt_box2=M.Tensor.from_numpy(np.fromfile("../train_io/yolov3_darknet53_input3.bin", dtype=np.float32))
        batch_gt_box2=M.Tensor.reshape(batch_gt_box2, (3,50,4))
        
# sys.exit()

net = YoloWithLossCell(n)

# optimizer = M.nn.Momentum(net.trainable_params(), 0.001, 0.9, use_nesterov=False)
optimizer = M.nn.Momentum(net.trainable_params(), 0.0, 0.9, use_nesterov=False)

loss_scale_value = 1.0
loss_scale = M.train.loss_scale_manager.FixedLossScaleManager(loss_scale_value, drop_overflow_update=False)

# build_train_network replaces TrainWrap
net = M.build_train_network(net, optimizer, loss_scale_manager=None,
                                          level="O0", keep_batchnorm_fp32=True)


if check_inf==True:
    export(n, image, file_name="yolov3_darknet53_fwd", file_format='MINDIR')
else:
    export(net, image, batch_y_true_0, batch_y_true_1, batch_y_true_2, batch_gt_box0, batch_gt_box1, batch_gt_box2, file_name="yolov3_darknet53_train", file_format='MINDIR')

print("finish export")

# setupGradPrint(net)
n.set_train(False)
y = n(image)

if check_inf==False:
    n.set_train(True)
    for i in range(epoch_num):
        z = net(image, batch_y_true_0, batch_y_true_1, batch_y_true_2, batch_gt_box0, batch_gt_box1, batch_gt_box2)

    n.set_train(False)
    y2 = n(image)

# print("\nsizes: \n")

# print("\ny2[0][0] shape: ", y2[0][0].shape, y2[0][0].size) 
# print("\ny2[0][1] shape: ", y2[0][1].shape, y2[0][1].size) 
# print("\ny2[0][2] shape: ", y2[0][2].shape, y2[0][2].size) 
# print("\ny2[0][3] shape: ", y2[0][3].shape, y2[0][3].size) 
# print("\ny2[1][0] shape: ", y2[1][3].shape, y2[1][3].size) 
# print("\ny2[1][1] shape: ", y2[1][1].shape, y2[1][1].size) 
# print("\ny2[1][2] shape: ", y2[1][2].shape, y2[1][2].size) 
# print("\ny2[1][3] shape: ", y2[1][3].shape, y2[1][3].size) 
# print("\ny2[2][0] shape: ", y2[2][0].shape, y2[2][0].size) 
# print("\ny2[2][1] shape: ", y2[2][1].shape, y2[2][1].size) 
# print("\ny2[2][2] shape: ", y2[2][2].shape, y2[2][2].size) 
# print("\ny2[2][3] shape: ", y2[2][3].shape, y2[2][3].size) 

# print("\ny2[2][1] : ", y2[2][1])


# save inputs\outputs files
name = "../train_io/yolov3_darknet53"
# inf input
if check_inf==True:
    saveT(image, name + "_input1.bin")
    saveT(t[2][2], name + "_output1.bin")
    # saveT(t[2][3], name + "_output2.bin")
    # saveT(t[1][3], name + "_output3.bin")
    # saveT(t[1][2], name + "_output4.bin")
    # saveT(t[0][3], name + "_output5.bin")
    # saveT(t[0][2], name + "_output6.bin")
    # saveT(t[2][1], name + "_output7.bin")
    # saveT(t[1][1], name + "_output8.bin")
    # saveT(t[0][1], name + "_output9.bin")
else:
    saveT(image, name + "_input2.bin")
    
    saveT(batch_y_true_2, name + "_input1.bin")
    saveT(batch_gt_box2, name + "_input3.bin")
    
    saveT(batch_y_true_1, name + "_input4.bin")
    saveT(batch_gt_box1, name + "_input5.bin")
    
    saveT(batch_y_true_0, name + "_input6.bin")
    saveT(batch_gt_box0, name + "_input7.bin")
    
    # Save the prediction tensors for comparison
    # saveT(y2[0][1], name + "_output3.bin")
    # saveT(y2[1][1], name + "_output1.bin") 
    # saveT(y2[2][1], name + "_output2.bin")

    saveT(y[0][1], name + "_output3.bin")
    saveT(y[1][1], name + "_output1.bin") 
    saveT(y[2][1], name + "_output2.bin")



