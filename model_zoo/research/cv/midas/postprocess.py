import os
import glob
import cv2
import json
from PIL import Image
import numpy as np
import argparse
import mindspore.ops as ops
from mindspore import Tensor
from mindspore import dtype as mstype
from src.util import depth_read_kitti, depth_read_sintel, BadPixelMetric




def get_eval_result(img_path, result_path,data_name):
    all_path = img_path.split('/')
    tempfilename = all_path[-1]
    filename, _ = os.path.splitext(tempfilename)
    id_feature_result_file = ""
    if data_name == "Kitti":
        seq = all_path[-3]
        id_feature_result_file = os.path.join(result_path, seq, filename + "_0.bin")
        print("result_file path is ",id_feature_result_file)
        #id_feature = np.fromfile(id_feature_result_file, dtype=np.float32).reshape(1, 1, 375, 1242)

    elif data_name == "Sintel":
        seq = all_path[-2]
        id_feature_result_file = os.path.join(result_path, seq, filename + "_0.bin")
       #id_feature = np.fromfile(id_feature_result_file, dtype=np.float32).reshape(1, 384, 384)

    elif data_name == "TUM":
        id_feature_result_file = os.path.join(result_path, filename + "_0.bin")
        #id_feature = np.fromfile(id_feature_result_file, dtype=np.float32).reshape(1, 384, 384)
    else:
        #id_feature = np.zeros((1,384,384))
        print("no data_name")

    id_feature = np.fromfile(id_feature_result_file, dtype=np.float32).reshape(1, 384, 384)
    #print("id_feature ", id_feature)
    #id_feature = np.array(id_feature, np.float32)

    return id_feature


def eval_Kitti(data_path,result_path,mask_path=None):
    image_path = glob.glob(os.path.join(data_path, '*', 'image', '*.png'))
    print("image_path is ",image_path)
    loss_sum = 0
    metric = BadPixelMetric(1.25, 80, 'KITTI')
    for ind, file_name in enumerate(image_path):
        print(f"processing: {ind + 1} / {len(image_path)}")
        prediction = get_eval_result(file_name, result_path, "Kitti") 
        #prediction = prediction / 255
        print(prediction)
        all_path = file_name.split('/')
        depth_path_name = all_path[-1].split('.')[0]
        depth = depth_read_kitti(os.path.join(data_path, all_path[-3], 'depth', depth_path_name + '.png'))  # (436,1024)
        print("depth_path ",os.path.join(data_path, all_path[-3], 'depth', depth_path_name + '.png'))
        print("depth", depth)
        depth = np.expand_dims(depth, 0)
        mask = (depth > 0) & (depth < 80)

        print("prediction shape ", prediction.shape)
        #prediction = np.resize(prediction, mask.shape)
        prediction = np.squeeze(prediction)
        prediction = cv2.resize(prediction,(mask.shape[2],mask.shape[1]))

        loss = metric(prediction, depth, mask)
        print('loss is ', loss)
        loss_sum += loss

    print(f"Kitti bad pixel: {loss_sum / len(image_path):.3f}")
    return loss_sum / len(image_path)

def eval_TUM(datapath, result_path):
    metric = BadPixelMetric(1.25, 10, 'TUM')
    loss_sum = 0
    file_path = os.path.join(datapath, 'rgbd_dataset_freiburg2_desk_with_person', 'associate.txt')
    num = 0
    all_path = file_path.split('/')
    for line in open(file_path):
        num += 1
        print(f"processing: {num}")
        data = line.split('\n')[0].split(' ')
        image_path = os.path.join(datapath, all_path[-2], data[0])  # (480,640,3)
        print("image_path is ",image_path)
        depth_path = os.path.join(datapath, all_path[-2], data[1])  # (480,640,3)
        prediction = get_eval_result(image_path, result_path, "TUM")
        depth = cv2.imread(depth_path)[:, :, 0] / 5000
        depth = np.expand_dims(depth, 0)
        mask = (depth > 0) & (depth < 10)

        print("prediction shape ", prediction.shape)
        #prediction = np.resize(prediction, mask.shape)
        prediction = np.squeeze(prediction)
        prediction = cv2.resize(prediction,(mask.shape[2],mask.shape[1]))
        loss = metric(prediction, depth, mask)
        print('loss is ', loss)
        loss_sum += loss
    print(f"TUM bad pixel: {loss_sum / num:.3f}")
    return loss_sum / num

def eval_Sintel(data_path,result_path,mask_path=None):

    image_path = glob.glob(os.path.join(data_path, 'final_left', '*', '*.png'))
    loss_sum = 0
    metric = BadPixelMetric(1.25, 72, 'sintel')
    for ind, file_name in enumerate(image_path):
        print(f'processing: {ind + 1} / {len(image_path)}')
        prediction = get_eval_result(file_name, result_path, "Sintel")
        #prediction = prediction / 255
        print(prediction)
        all_path = file_name.split('/')
        depth_path_name = all_path[-1].split('.')[0]
        depth = depth_read_sintel(os.path.join(data_path, 'depth',all_path[-2],  depth_path_name + '.dpt'))  # (436,1024)
        print("depth_path ",os.path.join(data_path, 'depth', all_path[-2], depth_path_name + '.dpt'))
        print("depth", depth.shape)
        #depth = np.expand_dims(depth, 0)
        
        mask1 = np.array(Image.open(os.path.join(data_path,'occlusions', all_path[-2], all_path[-1]))).astype(int)
        mask1 = mask1 / 255

        mask = (mask1 == 1)&(depth > 0) & (depth < 80)
        depth = np.expand_dims(depth, 0)
        mask = np.expand_dims(mask, 0)
        print("prediction shape ", prediction.shape)
        #prediction = np.resize(prediction, mask.shape)
        prediction = np.squeeze(prediction)
        prediction = cv2.resize(prediction,(mask.shape[2],mask.shape[1]))

        loss = metric(prediction, depth, mask)
        print('loss is ', loss)
        loss_sum += loss

    print(f"Sintel bad pixel: {loss_sum / len(image_path):.3f}")
    return loss_sum / len(image_path)


def run_eval(args):
    results ={}
    if args.dataset_name == 'Kitti': 
        data_path = args.dataset_path + '/Kitti_raw_data/'
        result_path = args.result_path + '/Kitti/'
        results[args.dataset_name] = eval_Kitti(data_path=data_path, result_path= result_path)
    elif args.dataset_name == 'Sintel':
        data_path = args.dataset_path + '/Sintel/'
        result_path = args.dataset_path + '/Sintel/'
        results[args.dataset_name] = eval_Sintel(data_path=data_path, result_path= result_path)
    elif args.dataset_name == 'TUM':
        data_path = args.dataset_path + '/TUM/'
        result_path = args.dataset_path + '/TUM/TUM/'
        results[args.dataset_name] = eval_TUM(data_path=data_path, result_path= result_path)
    
    
    print(results)
    json.dump(results, open('./result_val.json', 'w'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', default='../dataset/',
                        help='dataset path')
    parser.add_argument('--result_path', default='./result_Files',
                        help='bin path')
    parser.add_argument('--dataset_name', default='TUM',
                        help='dataset name')
    args = parser.parse_args()
    run_eval(args)
