import mindspore
from src.midas_net import MidasNet
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from src.utils.transforms import Resize, PrepareForNet, NormalizeImage
import numpy as np
import mindspore.dataset as ds
import mindspore.ops as ops
import mindspore.nn as nn
from mindspore import Tensor, Model
from mindspore import context, DatasetHelper, Model
from mindspore import dtype as mstype
import argparse
from src.util import depth_read_kitti, depth_read_sintel, BadPixelMetric
import cv2
import glob
import csv
import os
from PIL import Image
import json
import struct
from src.config import config


def eval_Kitti(data_path, net):
    img_input_1 = Resize(config.img_width,
                         config.img_height,
                         resize_target=True,
                         keep_aspect_ratio=True,
                         ensure_multiple_of=32,
                         resize_method="upper_bound",
                         image_interpolation_method=cv2.INTER_CUBIC, )
    img_input_2 = NormalizeImage(mean=config.nm_img_mean, std=config.nm_img_std)
    img_input_3 = PrepareForNet()

    metric = BadPixelMetric(1.25, 80, 'KITTI')
    loss_sum = 0
    sample = {}
    image_path = glob.glob(os.path.join(data_path, '*', 'image', '*.png'))

    num = 0

    for ind, file_name in enumerate(image_path):
        num += 1
        print(f"processing: {num} / {len(image_path)}")
        image = np.array(Image.open(file_name)).astype(float)  # (436,1024,3)
        image = image / 255
        print(file_name)
        all_path = file_name.split('/')
        depth_path_name = all_path[-1].split('.')[0]

        depth = depth_read_kitti(os.path.join(data_path, all_path[-3], 'depth', depth_path_name + '.png'))  # (436,1024)
        mask = (depth > 0) & (depth < 80)
        sample['image'] = image
        sample["depth"] = depth
        sample["mask"] = mask
        sample = img_input_1(sample)
        sample = img_input_2(sample)
        sample = img_input_3(sample)
        # print('transform later', sample['image'].shape)
        sample['image'] = Tensor([sample["image"]], mstype.float32)
        sample['depth'] = Tensor([sample["depth"]], mstype.float32)
        sample['mask'] = Tensor([sample["mask"]], mstype.int32)

        print(sample['image'].shape, sample['depth'].shape)
        prediction = net(sample['image'])

        mask = sample['mask'].asnumpy()
        depth = sample['depth'].asnumpy()

        expand_dims = ops.ExpandDims()
        prediction = expand_dims(prediction, 0)
        resize_bilinear = ops.ResizeBilinear(mask.shape[1:])
        prediction = resize_bilinear(prediction)
        prediction = np.squeeze(prediction.asnumpy())
        loss = metric(prediction, depth, mask)

        print('loss is ', loss)
        loss_sum += loss

    print(f"Kitti bad pixel: {loss_sum / num:.3f}")
    return loss_sum / num


def eval_TUM(datapath, net):
    img_input_1 = Resize(config.img_width,
                         config.img_height,
                         resize_target=True,
                         keep_aspect_ratio=True,
                         ensure_multiple_of=32,
                         resize_method="upper_bound",
                         image_interpolation_method=cv2.INTER_CUBIC, )
    img_input_2 = NormalizeImage(mean=config.nm_img_mean, std=config.nm_img_std)
    img_input_3 = PrepareForNet()

    # get data

    metric = BadPixelMetric(1.25, 10, 'TUM')
    loss_sum = 0
    sample = {}
    file_path = glob.glob(os.path.join(datapath, '*_person', 'associate.txt'))

    num = 0
    for ind in file_path:
        all_path = ind.split('/')

        for line in open(ind):
            num += 1
            print(f"processing: {num}")
            data = line.split('\n')[0].split(' ')
            image_path = os.path.join(datapath, all_path[-2], data[0])  # (480,640,3)
            depth_path = os.path.join(datapath, all_path[-2], data[1])  # (480,640,3)
            image = cv2.imread(image_path) / 255
            depth = cv2.imread(depth_path)[:, :, 0] / 5000
            mask = (depth > 0) & (depth < 10)
            print('mask is ', np.unique(mask))
            sample['image'] = image
            sample["depth"] = depth
            sample["mask"] = mask

            sample = img_input_1(sample)
            sample = img_input_2(sample)
            sample = img_input_3(sample)

            sample['image'] = Tensor([sample["image"]], mstype.float32)
            sample['depth'] = Tensor([sample["depth"]], mstype.float32)
            sample['mask'] = Tensor([sample["mask"]], mstype.int32)

            print(sample['image'].shape, sample['depth'].shape)
            prediction = net(sample['image'])
            mask = sample['mask'].asnumpy()
            depth = sample['depth'].asnumpy()
            expand_dims = ops.ExpandDims()
            prediction = expand_dims(prediction, 0)
            print(prediction.shape, mask.shape)
            resize_bilinear = ops.ResizeBilinear(mask.shape[1:])
            prediction = resize_bilinear(prediction)
            prediction = np.squeeze(prediction.asnumpy())

            loss = metric(prediction, depth, mask)

            print('loss is ', loss)
            loss_sum += loss

    print(f"TUM bad pixel: {loss_sum / num:.2f}")

    return loss_sum / num


def eval_Sintel(datapath, net):
    img_input_1 = Resize(config.img_width,
                         config.img_height,
                         resize_target=True,
                         keep_aspect_ratio=True,
                         ensure_multiple_of=32,
                         resize_method="upper_bound",
                         image_interpolation_method=cv2.INTER_CUBIC, )
    img_input_2 = NormalizeImage(mean=config.nm_img_mean, std=config.nm_img_std)
    img_input_3 = PrepareForNet()

    # get data

    metric = BadPixelMetric(1.25, 72, 'sintel')
    loss_sum = 0
    sample = {}
    image_path = glob.glob(os.path.join(datapath, 'final_left', '*', '*.png'))

    num = 0
    for ind, file_name in enumerate(image_path):
        num += 1
        print(f"processing: {num} / {len(image_path)}")
        image = np.array(Image.open(file_name)).astype(float)  # (436,1024,3)
        image = image / 255
        print(file_name)
        all_path = file_name.split('/')
        depth_path_name = all_path[-1].split('.')[0]

        depth = depth_read_sintel(os.path.join(datapath, 'depth', all_path[-2], depth_path_name + '.dpt'))  # (436,1024)

        mask1 = np.array(Image.open(os.path.join(datapath, 'occlusions', all_path[-2], all_path[-1]))).astype(int)
        mask1 = mask1 / 255

        mask = (mask1 == 1) & (depth > 0) & (depth < 72)
        sample['image'] = image
        sample["depth"] = depth
        sample["mask"] = mask
        sample = img_input_1(sample)
        sample = img_input_2(sample)
        sample = img_input_3(sample)
        sample['image'] = Tensor([sample["image"]], mstype.float32)
        sample['depth'] = Tensor([sample["depth"]], mstype.float32)
        sample['mask'] = Tensor([sample["mask"]], mstype.int32)

        print(sample['image'].shape, sample['depth'].shape)
        prediction = net(sample['image'])

        mask = sample['mask'].asnumpy()
        depth = sample['depth'].asnumpy()

        expand_dims = ops.ExpandDims()
        prediction = expand_dims(prediction, 0)
        resize_bilinear = ops.ResizeBilinear(mask.shape[1:])
        prediction = resize_bilinear(prediction)
        prediction = np.squeeze(prediction.asnumpy())
        loss = metric(prediction, depth, mask)

        print('loss is ', loss)
        loss_sum += loss

    print(f"sintel bad pixel: {loss_sum / len(image_path):.3f}")
    return loss_sum / len(image_path)


def eval_ETH3D(datapath, net):
    img_input_1 = Resize(config.img_width,
                         config.img_height,
                         resize_target=True,
                         keep_aspect_ratio=True,
                         ensure_multiple_of=32,
                         resize_method="upper_bound",
                         image_interpolation_method=cv2.INTER_CUBIC, )
    img_input_2 = NormalizeImage(mean=config.nm_img_mean, std=config.nm_img_std)
    img_input_3 = PrepareForNet()

    metric = BadPixelMetric(1.25, 72, 'ETH3D')

    loss_sum = 0
    sample = {}
    image_path = glob.glob(os.path.join(datapath, '*', 'images', 'dslr_images', '*.JPG'))
    num = 0
    for ind, file_name in enumerate(image_path):
        num += 1
        print(f"processing: {num} / {len(image_path)}")
        image = cv2.imread(file_name) / 255
        all_path = file_name.split('/')
        depth_path = os.path.join(datapath, all_path[-4], "ground_truth_depth", 'dslr_images', all_path[-1])
        depth = []
        with open(depth_path, 'rb') as f:
            data = f.read(4)
            while data:
                depth.append(struct.unpack('f', data))
                data = f.read(4)
            depth = np.reshape(np.array(depth), (4032, -1))
        mask = (depth > 0) & (depth < 72)
        sample['image'] = image
        sample["depth"] = depth
        sample["mask"] = mask

        sample = img_input_1(sample)
        sample = img_input_2(sample)
        sample = img_input_3(sample)
        sample['image'] = Tensor([sample["image"]], mstype.float32)
        sample['depth'] = Tensor([sample["depth"]], mstype.float32)
        sample['mask'] = Tensor([sample["mask"]], mstype.int32)

        prediction = net(sample['image'])

        mask = sample['mask'].asnumpy()
        depth = sample['depth'].asnumpy()

        expand_dims = ops.ExpandDims()
        prediction = expand_dims(prediction, 0)
        resize_bilinear = ops.ResizeBilinear(mask.shape[1:])
        prediction = resize_bilinear(prediction)
        prediction = np.squeeze(prediction.asnumpy())
        loss = metric(prediction, depth, mask)

        print('loss is ', loss)
        loss_sum += loss

    print(f"ETH3D bad pixel: {loss_sum / num:.3f}")

    return loss_sum / num


def eval_NYU(net, data_set, metric):
    expand = ops.ExpandDims()
    count = 0
    loss_num = 0
    data_size = data_set.get_dataset_size()
    for data in data_set.create_dict_iterator():
        count += 1
        print("NYU is {}/{}".format(count, data_size))
        prediction = net(data['image'])
        prediction = expand(prediction, 0)
        target = data['depth'].asnumpy()
        mask = data['mask'].asnumpy()
        resize_bilinear = ops.ResizeBilinear(mask.shape[1:])
        prediction = resize_bilinear(prediction)
        prediction = np.squeeze(prediction.asnumpy())
        loss = metric(prediction, target, mask)

        loss_num += loss

        print('loss is ', loss)

    loss_num /= data_size
    return loss_num


def eval_DIW(datapath, net):
    img_input_1 = Resize(config.img_width,
                         config.img_height,
                         resize_target=True,
                         keep_aspect_ratio=True,
                         ensure_multiple_of=32,
                         resize_method="upper_bound",
                         image_interpolation_method=cv2.INTER_CUBIC, )
    img_input_2 = NormalizeImage(mean=config.nm_img_mean, std=config.nm_img_std)
    img_input_3 = PrepareForNet()
    loss_sum = 0
    num = 0
    sample = {}
    file_path = os.path.join(datapath, 'DIW_Annotations', 'DIW_test.csv')
    with open(file_path) as f:
        reader = list(csv.reader(f))
        for (i, row) in enumerate(reader):
            if i % 2 == 0:
                path = row[0].split('/')
                sample['file_name'] = os.path.join(datapath, path[-2], path[-1])
                sample['image'] = cv2.imread(sample['file_name']) / 255
            else:
                sample['depths'] = row
                if not os.path.exists(sample['file_name']):
                    continue
                num += 1  # 图片个数+1
                print(f"processing: {num}")
                sample = img_input_1(sample)
                sample = img_input_2(sample)
                sample = img_input_3(sample)
                sample['image'] = Tensor([sample["image"]], mstype.float32)
                prediction = net(sample['image'])
                shape_w, shape_h = [int(sample['depths'][-2]), int(sample['depths'][-1])]
                expand_dims = ops.ExpandDims()
                prediction = expand_dims(prediction, 0)
                resize_bilinear = ops.ResizeBilinear((shape_h, shape_w))
                prediction = resize_bilinear(prediction)
                prediction = np.squeeze(prediction.asnumpy())

                pixtel_a = prediction[int(sample['depths'][0]) - 1][int(sample['depths'][1]) - 1]
                pixtel_b = prediction[int(sample['depths'][2]) - 1][int(sample['depths'][3]) - 1]
                if pixtel_a > pixtel_b:
                    if sample['depths'][4] == '>':
                        loss_sum += 1
                if pixtel_a < pixtel_b:
                    if sample['depths'][4] == '<':
                        loss_sum += 1
                print(f"bad pixel: {(num - loss_sum) / num:.4f}")
    return (num - loss_sum) / num


def run_eval():
    datapath_TUM = config.datapath_TUM
    datapath_Sintel = config.datapath_Sintel
    datapath_ETH3D = config.datapath_ETH3D
    datapath_Kitti = config.datapath_Kitti
    datapath_DIW = config.datapath_DIW
    # data_set = ds.MindDataset(dataset_file="NYU.mindrecord")
    # data_set = data_set.batch(1, drop_remainder=True)

    net = MidasNet()
    param_dict = load_checkpoint(config.ckpt_path)
    load_param_into_net(net, param_dict)
    metric = BadPixelMetric()
    results = {}
    if config.data_name == 'Sintel' or config.data_name == "all":
        result_sintel = eval_Sintel(datapath_Sintel, net)
        results['Sintel'] = result_sintel
    if config.data_name == 'Kitti' or config.data_name == "all":
        result_kitti = eval_Kitti(datapath_Kitti, net)
        results['Kitti'] = result_kitti
    if config.data_name == 'TUM' or config.data_name == "all":
        result_tum = eval_TUM(datapath_TUM, net)
        results['TUM'] = result_tum
    if config.data_name == 'DIW' or config.data_name == "all":
        result_DIW = eval_DIW(datapath_DIW, net)
        results['DIW'] = result_DIW
    if config.data_name == 'ETH3D' or config.data_name == "all":
        result_ETH3D = eval_ETH3D(datapath_ETH3D, net)
        results['ETH3D'] = result_ETH3D

    # result_nyu = eval_NYU(net, data_set, metric)

    print(results)
    json.dump(results, open(config.ann_file, 'w'))


if __name__ == '__main__':
    context.set_context(mode=context.GRAPH_MODE, device_target=config.device_target, device_id=config.device_id)
    run_eval()
