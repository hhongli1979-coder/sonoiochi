# coding = utf-8
# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
import numpy as np
import MxpiDataType_pb2 as MxpiDataType
from StreamManagerApi import StreamManagerApi
from StreamManagerApi import MxDataInput, StringVector
import time
from config import config


def l2normalize(features):
    epsilon = 1e-12
    l2norm = np.sum(np.abs(features) ** 2, axis=1, keepdims=True) ** (1. / 2)
    l2norm[np.logical_and(l2norm < 0, l2norm > -epsilon)] = -epsilon
    l2norm[np.logical_and(l2norm >= 0, l2norm < epsilon)] = epsilon
    return features / l2norm


def check_minmax(data, min_value=0.99, max_value=1.01):
    min_data = data.min()
    max_data = data.max()
    if np.isnan(min_data) or np.isnan(max_data):
        print('ERROR, nan happened, please check if used fp16 or other error')
        raise Exception
    if min_data < min_value or max_data > max_value:
        print('ERROR, min or max is out if range, range=[{}, {}], minmax=[{}, {}]'.format(
            min_value, max_value, min_data, max_data))
        raise Exception


def generate_test_pair(jk_list, zj_list):
    '''generate_test_pair'''
    file_paths = [jk_list, zj_list]
    jk_dict = {}
    zj_dict = {}
    jk_zj_dict_list = [jk_dict, zj_dict]
    # 下面这一段代码是将每个list中的标签（id） 所对应的图片放进一个list里面 就比如liuyi这个人有n张图片 那么x_dict【liuyi】里面就可以取出n张对应图片的路径
    for path, x_dict in zip(file_paths, jk_zj_dict_list):
        with open(path, 'r') as fr:
            for line in fr:
                # 这个才是真正读到的label
                label = line.strip().split(' ')[1]
                tmp = x_dict.get(label, [])
                tmp.append(line.strip())
                x_dict[label] = tmp
    zj2jk_pairs = []
    # 这里就是zj 和jk两个list里面都存放了 id对应的路径 所以就把他们俩直接结合起来
    for key in jk_dict:
        jk_file_list = jk_dict[key]
        zj_file_list = zj_dict[key]
        for zj_file in zj_file_list:
            zj2jk_pairs.append([zj_file, jk_file_list])
    return zj2jk_pairs


class DistributedSampler():
    '''DistributedSampler'''

    def __init__(self, dataset):
        self.dataset = dataset
        self.num_replicas = 1
        self.rank = 0
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        # print("num_samples is ", self.num_samples)

    def __iter__(self):
        # 这里的len(self.dataset表示的就是测试图片中的人数)
        indices = list(range(len(self.dataset)))
        indices = indices[self.rank::self.num_replicas]
        return iter(indices)

    def __len__(self):
        return self.num_samples


def topk(matrix, k, axis=1):
    '''topk'''
    if axis == 0:
        row_index = np.arange(matrix.shape[1 - axis])
        topk_index = np.argpartition(-matrix, k, axis=axis)[0:k, :]
        topk_data = matrix[topk_index, row_index]
        topk_index_sort = np.argsort(-topk_data, axis=axis)
        topk_data_sort = topk_data[topk_index_sort, row_index]
        topk_index_sort = topk_index[0:k, :][topk_index_sort, row_index]
    else:
        column_index = np.arange(matrix.shape[1 - axis])[:, None]
        topk_index = np.argpartition(-matrix, k, axis=axis)[:, 0:k]
        topk_data = matrix[column_index, topk_index]
        topk_index_sort = np.argsort(-topk_data, axis=axis)
        topk_data_sort = topk_data[column_index, topk_index_sort]
        topk_index_sort = topk_index[:, 0:k][column_index, topk_index_sort]
    return topk_data_sort, topk_index_sort


def cal_topk(idx, zj2jk_pairs, test_embedding_tot, dis_embedding_tot):
    '''cal_topk'''
    print('start idx:{} subprocess...'.format(idx))
    correct = np.array([0] * 2)
    tot = np.array([0])

    # 这里就是得到 zj的label  以及 这个人对应的所有图片
    zj, jk_all = zj2jk_pairs[idx]
    # print("zj is ", zj)
    # print("jk_all is ", jk_all)
    # 获取该id的特征向量
    zj_embedding = test_embedding_tot[zj]
    # print("test_embedding_tot is ", test_embedding_tot)
    # 这里是将jk中的zj所对应的所有图片的特征向量全部取出来
    jk_all_embedding = np.concatenate([np.expand_dims(test_embedding_tot[jk], axis=0) for jk in jk_all], axis=0)
    print("jk_all_embedding shape is ", jk_all_embedding.shape)
    print('INFO, calculate top1 acc index:{}, zj_embedding shape:{}'.format(idx, zj_embedding.shape))
    print('INFO, calculate top1 acc index:{}, jk_all_embedding shape:{}'.format(idx, jk_all_embedding.shape))

    test_time = time.time()
    # mm 是zj中的向量 乘以 dis_embedding中所有的向量得来的 zj(1,256) dis(257,256)
    mm = np.matmul(np.expand_dims(zj_embedding, axis=0), dis_embedding_tot)
    print("mm shape is ", mm.shape)
    # 这里将维度（1，N） 变成了 （N，）
    top100_jk2zj = np.squeeze(topk(mm, 100)[0], axis=0)
    print(" top100_jk2zj.shape ", top100_jk2zj.shape)

    top100_zj2jk = topk(np.matmul(jk_all_embedding, dis_embedding_tot), 100)[0]
    print(" top100_zj2jk.shape ", top100_zj2jk.shape)
    test_time_used = time.time() - test_time
    print('INFO, calculate top1 acc index:{}, np.matmul().top(100) time used:{:.2f}s'.format(
        idx, test_time_used))
    tot[0] = len(jk_all)

    # 这个top100_jk2zj是dis_dataset给出的向量
    for i, jk in enumerate(jk_all):
        # print("jk_embedding is ", jk)
        jk_embedding = test_embedding_tot[jk]
        similarity = np.dot(jk_embedding, zj_embedding)
        print("similarity is ", similarity)
        if similarity > top100_jk2zj[0]:
            correct[0] += 1
        if similarity > top100_zj2jk[i, 0]:
            correct[1] += 1
    return correct, tot


def run_eval(test_img_predix, test_img_list, dis_img_predix, dis_img_list):
    """ init stream manager """
    stream_manager_api = StreamManagerApi()
    ret = stream_manager_api.InitManager()
    if ret != 0:
        print("Failed to init Stream manager, ret=%s" % str(ret))
        exit()

    """ create streams by pipeline config file """
    with open("../pipeline/facerecognition.pipeline", 'rb') as f:
        pipelineStr = f.read()
    ret = stream_manager_api.CreateMultipleStreams(pipelineStr)

    if ret != 0:
        print("Failed to create Stream, ret=%s" % str(ret))
        exit()

    """ Construct the input of the stream"""
    data_input = MxDataInput()

    """ 读取zj_list和jk_list """
    zj_jk_labels = []
    zj_jk_imgs = []

    """ jk's txt first  zj's txt second """
    for file in test_img_list:
        with open(file, 'r') as ft:
            lines = ft.readlines()
            for line in lines:
                imgpath = line.strip().split(" ")[0]
                zj_jk_imgs.append(imgpath)
                zj_jk_labels.append(line.strip())
    """ test img total number """
    img_tot = len(zj_jk_labels)
    print("*" * 20, "total img number is {}".format(img_tot))

    """ This is the feature vector used to store the images in jk and zj """
    test_embedding_tot_np = np.zeros((img_tot, config.emb_size))
    test_img_labels = zj_jk_labels

    """ Read the images in turn and get the corresponding feature vectors """
    for index in range(img_tot):
        file_path = zj_jk_imgs[index]

        with open(file_path, 'rb') as f:
            print("processing img ", file_path)
            data_input.data = f.read()

        stream_name = b'im_resnetface'
        in_plugin_id = 0
        unique_id = stream_manager_api.SendData(stream_name, in_plugin_id, data_input)
        if unique_id < 0:
            print("Failed to send data to stream.")
            exit()
        """ # Obtain the inference result by specifying streamName and uniqueId. """
        """ The keys store the names of the reasoning plugins in the pipeline file  """
        keys = [b"mxpi_tensorinfer0"]
        keyVec = StringVector()
        for key in keys:
            keyVec.push_back(key)

        infer_result = stream_manager_api.GetProtobuf(stream_name, unique_id, keyVec)
        """ Since the output of mxpi_tensorinfer is tensorpackagelist, it needs a corresponding data type for storage"""
        """ create a data type """
        result = MxpiDataType.MxpiTensorPackageList()
        result.ParseFromString(infer_result[0].messageBuf)
        """ 这里的dtype是获取模型推理之后的结构的数据类型 如果在转换成om的时候 没有添加output_type=FP32 那么就需要将dtype=float16才行  """
        result = np.frombuffer(result.tensorPackageVec[0].tensorVec[0].dataStr, dtype='float32')
        """there maybe result shape is (256,) so make shape (emb_size , ) to (1, emb_size) and convert dtype FP16 TO 
        FP32 """
        out = np.expand_dims(result, axis=0)
        out = out.astype(np.float32)
        """ Regularize the vector by l2 """
        embeddings = l2normalize(out)
        test_embedding_tot_np[index] = embeddings[0]
    # there aim is to check value
    try:
        check_minmax(np.linalg.norm(test_embedding_tot_np, ord=2, axis=1))
    except ValueError:
        print("-" * 20, "error occur!!")

    # Construct the feature vectors of the images in the test set as key-value pairs ,Use each line of the txt as a key
    test_embedding_tot = {}
    for index in range(img_tot):
        test_embedding_tot[test_img_labels[index]] = test_embedding_tot_np[index]

    # for dis images
    dis_labels = []
    dis_img = []
    with open(dis_img_list[0], 'r') as ft:
        lines = ft.readlines()
        for line in lines:
            imgpath = line.strip().split(" ")[0]
            dis_labels.append(imgpath)
            dis_img.append(line.strip())
    dis_img_tot = len(dis_labels)
    dis_embedding_tot_np = np.zeros((dis_img_tot, config.emb_size))

    for index in range(dis_img_tot):
        file_path = dis_img[index]
        with open(file_path, 'rb') as f:
            print("processing img ", file_path)
            data_input.data = f.read()

        stream_name = b'im_resnetface'
        in_plugin_id = 0
        unique_id = stream_manager_api.SendData(stream_name, in_plugin_id, data_input)
        if unique_id < 0:
            print("Failed to send data to stream.")
            exit()
        keys = [b"mxpi_tensorinfer0"]
        keyVec = StringVector()
        for key in keys:
            keyVec.push_back(key)

        infer_result = stream_manager_api.GetProtobuf(stream_name, unique_id, keyVec)

        # 通过服务器上的样例来查看的
        result = MxpiDataType.MxpiTensorPackageList()
        result.ParseFromString(infer_result[0].messageBuf)
        result = np.frombuffer(result.tensorPackageVec[0].tensorVec[0].dataStr, dtype='float32')
        out = np.expand_dims(result, axis=0)
        out = out.astype(np.float32)
        embeddings = l2normalize(out)
        dis_embedding_tot_np[index] = embeddings[0]
        # there aim is to check value
    try:
        check_minmax(np.linalg.norm(dis_embedding_tot_np, ord=2, axis=1))
    except ValueError:
        print("-" * 20, "error occur!!")

    # convert the dis_embedding_tot_np shape to (emb_size , total dis img number)
    dis_embedding_tot_np = np.transpose(dis_embedding_tot_np, (1, 0))

    # find best match
    assert len(test_img_list) % 2 == 0
    task_num = int(len(test_img_list) / 2)
    correct = np.array([0] * (2 * task_num))
    tot = np.array([0] * task_num)

    # calculate the accuracy
    for i in range(int(len(test_img_list) / 2)):
        jk_list = test_img_list[2 * i]
        zj_list = test_img_list[2 * i + 1]

        # merge the data (zj and jk)
        zj2jk_pairs = sorted(generate_test_pair(jk_list, zj_list))
        print("-" * 20, "数据融合完成!")

        # Here you only need the number of samplers, that is, the number of test objects in zj_list.txt
        sampler = DistributedSampler(zj2jk_pairs)
        print('INFO, calculate top1 acc sampler len:{}'.format(len(sampler)))
        for idx in sampler:
            out1, out2 = cal_topk(idx, zj2jk_pairs, test_embedding_tot, dis_embedding_tot_np)
            correct[2 * i] += out1[0]
            correct[2 * i + 1] += out1[1]
            tot[i] += out2[0]

    print('tot={},correct={}'.format(tot, correct))

    for i in range(int(len(test_img_list) / 2)):
        test_set_name = 'test_dataset'
        zj2jk_acc = correct[2 * i] / tot[i]
        jk2zj_acc = correct[2 * i + 1] / tot[i]
        avg_acc = (zj2jk_acc + jk2zj_acc) / 2
        results = '[{}]: zj2jk={:.4f}, jk2zj={:.4f}, avg={:.4f}'.format(test_set_name, zj2jk_acc, jk2zj_acc, avg_acc)
        print(results)
    # destroy streams
    stream_manager_api.DestroyAllStreams()


if __name__ == '__main__':
    test_dir = config.test_dir
    test_img_predix = [os.path.join(test_dir, config.test_img_predix),
                       os.path.join(test_dir, config.test_img_predix)]

    test_img_list = [os.path.join(test_dir, config.test_img_list_jk),
                     os.path.join(test_dir, config.test_img_list_zj)]
    dis_img_predix = [os.path.join(test_dir, config.dis_img_predix)]
    dis_img_list = [os.path.join(test_dir, config.dis_img_list)]

    run_eval(test_img_predix, test_img_list, dis_img_predix, dis_img_list)
