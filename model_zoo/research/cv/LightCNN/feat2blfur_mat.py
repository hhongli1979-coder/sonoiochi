# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import os
import cv2
import numpy as np
import scipy.io
import argparse
from numba import jit

import mindspore
from mindspore import context, load_param_into_net, load_checkpoint, Tensor
import mindspore.ops as P


from src.lightcnn import LightCNN_9Layers4Test

parser = argparse.ArgumentParser(description='PyTorch ImageNet Feature Extracting')
parser.add_argument('--device_target', default='Ascend', choices=['Ascend', 'GPU', 'CPU'], type=str)
parser.add_argument('--device_id', default=0, type=int)
parser.add_argument('--resume', default='../ckpt/lightCNN_80_checkpoint.pth.tar',
                    type=str, metavar='PATH', help='path to latest checkpoint (default: none)')
parser.add_argument('--root_path',
                    default='/home/zsy/data/lfw/image',
                    type=str, metavar='PATH', help='root path of face images (default: none).')
parser.add_argument('--img_list',
                    default='src/image_list_for_blufr.txt',
                    type=str, metavar='PATH',
                    help='list of face images for feature extraction (default: none).')
parser.add_argument('--save_path', default='./LightCNN-9_lfw.mat',
                    type=str, metavar='PATH', help='save root path for features of face images.')
parser.add_argument('--num_classes', default=79077, type=int,  # !!!
                    metavar='N', help='number of classes (default: 79077)')
parser.add_argument('--config_file_path', type=str, default='src/blufr_lfw_config.mat')

args = parser.parse_args()


def extract_feature(img_list):
    model = LightCNN_9Layers4Test(num_classes=args.num_classes)

    # os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # # model = torch.nn.DataParallel(model)  # 测官方model的时候加并行
    # model = model.to(device)
    model.set_train(False)

    if os.path.isfile(args.resume):
        print("=> loading checkpoint '{}'".format(args.resume))
        params_dict = load_checkpoint(args.resume)
        load_param_into_net(model, params_dict)
    else:
        print("=> ERROR: No checkpoint found at '{}'".format(args.resume))
        exit(0)

    features_shape = (len(img_list), 256)
    features = np.empty(features_shape, dtype='float32', order='C')

    for idx, img_name in enumerate(img_list):
        print('%d images processed' % (idx + 1,))
        img = cv2.imread(os.path.join(args.root_path, img_name), cv2.IMREAD_GRAYSCALE)
        if img.shape != (128, 128):
            img = cv2.resize(img, (128, 128))
        img = np.reshape(img, (1, 1, 128, 128))
        inputs = img.astype(np.float32) / 255.0
        inputs = Tensor(inputs, mindspore.float32)
        _, feature = model(inputs)
        features[idx:idx + 1, :] = feature.asnumpy()

    return features


def load_image_list(img_dir, list_file_name):
    # list_file_path = os.path.join(img_dir, list_file_name)
    f = open(list_file_name, 'r')
    image_list = []
    for line in f:
        img_name = line[:-4]
        person_name = line[:img_name.rfind('_')]
        path = person_name + '/' + img_name + 'bmp'
        image_list.append(path)
    return image_list


def labels_list_to_float(labels):
    int_labels = []
    for e in labels:
        try:
            inte = int(e)
        except ValueError:
            print('Labels are not int numbers. A mapping will be used.')
            break
        int_labels.append(inte)
    if len(int_labels) == len(labels):
        return int_labels


def string_list_to_cells(lst):
    """
    Uses numpy.ndarray with dtype=object. When save to mat file using scipy.io.savemat, it will be a cell array.
    """
    cells = np.ndarray(len(lst), dtype='object')
    for i in range(len(lst)):
        cells[i] = lst[i]
    return cells


def extract_features_to_mat(image_dir,  list_file, save_path):
    img_list = load_image_list(image_dir, list_file)

    ftr = extract_feature(img_list)
    # float_labels = labels_list_to_float(labels)
    dic = {'Descriptors': ftr}
    scipy.io.savemat(save_path, dic)

    return

# todo
def compute_cosine_score(feature1, feature2):
    feature1_norm = np.linalg.norm(feature1)
    feature2_norm = np.linalg.norm(feature2)
    score = np.dot(feature1, feature2)/(feature1_norm * feature2_norm)
    return score


def normr(data):
    ratio = np.sqrt(np.sum(np.power(data, 2)))
    return data/ratio


@jit(nopython=True)
def bsxfun_eq(galLabels, probLabels, binaryLabels):
    for i in range(len(galLabels)):
        for j in range(len(probLabels)):
            binaryLabels[i, j] = 1 if galLabels[i] == probLabels[j] else 0
    return binaryLabels


@jit(nopython=True)
def bsxfun_eq2(galLabels, probLabels, binaryLabels):
    for i in range(len(galLabels)):
        for j in range(len(probLabels)):
            binaryLabels[i, j] = 1 if galLabels[i, j] == probLabels[j] else 0
    return binaryLabels


@jit(nopython=True)
def bsxfun_ge(genScore, thresholds):
    temp = np.zeros((len(genScore), len(thresholds)))
    for i in range(len(genScore)):
        for j in range(len(thresholds)):
            temp[i, j] = 1 if genScore[i] >= thresholds[j] else 0
    return temp


@jit(nopython=True)
def bsxfun_le(genScore, thresholds):
    temp = np.zeros((len(genScore), len(thresholds)))
    for i in range(len(genScore)):
        for j in range(len(thresholds)):
            temp[i, j] = 1 if genScore[i] <= thresholds[j] else 0
    return temp


@jit(nopython=True)
def bsxfun_and(T1, T2):
    temp = np.zeros((T2.shape[0], T2.shape[1], T1.shape[1]))
    for i in range(temp.shape[0]):
        for j in range(temp.shape[1]):
            for k in range(temp.shape[2]):
                temp[i, j, k] = 1 if T1[i, k]*T2[i, j] != 0 else 0
    return temp


def ismember(a, b):
    tf = np.in1d(a, b)
    index = np.array([(np.where(b == i))[0][-1] if t else 0 for i, t in zip(a, tf)])
    return tf, index


def EvalROC(score, galLabels, farPoints):
    probLabels = galLabels
    scoreMask = np.tril(np.ones_like(score), k=-1)  # 左下角全1的矩阵
    binaryLabels = np.zeros_like(score)
    binaryLabels = bsxfun_eq(galLabels, probLabels, binaryLabels)

    score_ = score[scoreMask == 1]  # 这边不确定
    binaryLabels_ = binaryLabels[scoreMask == 1]  # 这边不确定

    genScore = score_[binaryLabels_ == 1]
    impScore = score_[binaryLabels_ == 0]

    del score, score_, binaryLabels, binaryLabels_

    Nimp = len(impScore)
    falseAlarms = np.round(farPoints * Nimp)

    impScore = np.sort(impScore)
    impScore = impScore[::-1]

    isZeroFAR = np.zeros_like(falseAlarms)
    isZeroFAR[np.squeeze(np.where(falseAlarms == 0))] = 1

    isOneFAR = np.zeros_like(falseAlarms)
    isOneFAR[np.squeeze(np.where(falseAlarms == Nimp))] = 1

    thresholds = np.zeros_like(falseAlarms)
    for i in range(len(isZeroFAR)):
        thresholds[i] = impScore[int(falseAlarms[i])-1] if isZeroFAR[i] != 1 and isOneFAR[i] != 1 else 0

    highGenScore = genScore[genScore > impScore[0]]
    eps = 1.490116119384766e-08
    if len(highGenScore) == 0:
        thresholds[isZeroFAR == 1] = impScore[0] + eps
    else:
        thresholds[isZeroFAR == 1] = (impScore[0] + np.min(highGenScore)) / 2

    thresholds[isOneFAR == 1] = np.minimum(impScore[-1], np.min(genScore)) - np.sqrt(eps)  # 好像有一点点偏差

    FAR = falseAlarms / Nimp
    VR = np.mean(bsxfun_ge(genScore, thresholds), axis=0)

    return VR, FAR


def OpenSetROC(score, galLabels, probLabels, farPoints):
    rankPoints = np.zeros(19)
    for i in range(10):
        rankPoints[i] = i+1
        rankPoints[i+9] = (i+1)*10
    # rankPoints(rankPoints > length(galLabels)) = []; 这句好像没用
    probLabels = probLabels.T

    binaryLabels = np.zeros_like(score)
    binaryLabels = bsxfun_eq(galLabels, probLabels, binaryLabels)

    t = np.any(binaryLabels, axis=0)
    genProbIndex = np.squeeze(np.where(t))  # 这里索引差1
    impProbIndex = np.squeeze(np.where(~t))
    # Ngen = len(genProbIndex)
    Nimp = len(impProbIndex)
    falseAlarms = np.round(farPoints * Nimp)

    ''' get detection scores and matching ranks of each probe '''
    impScore = [np.max(score[:, i]) for i in impProbIndex]
    impScore = np.sort(impScore)
    impScore = impScore[::-1]

    S = np.zeros((score.shape[0], len(genProbIndex)))
    for i in range(len(genProbIndex)):
        S[:, i] = score[:, genProbIndex[i]]
    sortedIndex = np.argsort(S, axis=0)
    sortedIndex = np.flipud(sortedIndex)  # 这边索引差1
    M = np.zeros((binaryLabels.shape[0], len(genProbIndex)))
    for i in range(len(genProbIndex)):
        M[:, i] = binaryLabels[:, genProbIndex[i]]
    del binaryLabels
    S[M == 0] = -np.Inf
    del M
    genScore, genGalIndex = np.max(S, axis=0), np.argmax(S, axis=0)  # 这边索引差1
    del S
    temp = np.zeros_like(sortedIndex)
    temp = bsxfun_eq2(sortedIndex, genGalIndex, temp)
    probRanks = (temp != 0).argmax(axis=0)  # 这边索引差1
    del sortedIndex

    ''' compute thresholds '''
    isZeroFAR = np.zeros_like(falseAlarms)
    isZeroFAR[np.squeeze(np.where(falseAlarms == 0))] = 1

    isOneFAR = np.zeros_like(falseAlarms)
    isOneFAR[np.squeeze(np.where(falseAlarms == Nimp))] = 1

    thresholds = np.zeros_like(falseAlarms)
    for i in range(len(isZeroFAR)):
        thresholds[i] = impScore[int(falseAlarms[i])-1] if isZeroFAR[i] != 1 and isOneFAR[i] != 1 else 0

    highGenScore = genScore[genScore > impScore[0]]
    eps = 1.490116119384766e-08
    if len(highGenScore) == 0:
        thresholds[isZeroFAR == 1] = impScore[0] + eps
    else:
        thresholds[isZeroFAR == 1] = (impScore[0] + np.min(highGenScore)) / 2

    thresholds[isOneFAR == 1] = np.minimum(impScore[-1], np.min(genScore)) - np.sqrt(eps)

    ''' evaluate '''
    genScore = genScore.T
    T1 = bsxfun_ge(genScore, thresholds)
    T2 = bsxfun_le(probRanks, rankPoints)
    T = bsxfun_and(T1, T2)
    DIR = np.squeeze(np.mean(T, axis=0))  # 略有一点偏差
    FAR = falseAlarms / Nimp
    return DIR, FAR


def blufr_eval(lightcnn_mat_path, config_file_path):
    lightcnn_mat = scipy.io.loadmat(lightcnn_mat_path)
    Descriptors = lightcnn_mat['Descriptors']

    config_file = scipy.io.loadmat(config_file_path)
    # trainIndex = config_file['trainIndex'] # 由于不需要PCA所以这边没用
    testIndex = config_file['testIndex']
    galIndex = config_file['galIndex']
    probIndex = config_file['probIndex']
    labels = config_file['labels']

    veriFarPoints = [0]
    for i in range(1, 9):
        for j in range(1, 10):
            veriFarPoints.append(round(j*pow(10, i-9), 9-i))
    veriFarPoints.append(1)
    veriFarPoints = np.array(veriFarPoints)

    osiFarPoints = [0]
    for i in range(1, 5):
        for j in range(1, 10):
            osiFarPoints.append(round(j*pow(10, i-5), 5-i))
    osiFarPoints.append(1)
    osiFarPoints = np.array(osiFarPoints)

    rankPoints = []
    for i in range(0, 2):
        for j in range(1, 10):
            rankPoints.append(j*pow(10, i))
    rankPoints.append(100)
    rankPoints = np.array(rankPoints)

    reportVeriFar = 0.001
    reportOsiFar = 0.01
    reportRank = 1

    numTrials = len(testIndex)
    numVeriFarPoints = len(veriFarPoints)

    VR = np.zeros((numTrials, numVeriFarPoints))
    veriFAR = np.zeros((numTrials, numVeriFarPoints))

    numOsiFarPoints = len(osiFarPoints)
    numRanks = len(rankPoints)

    DIR = np.zeros((numRanks, numOsiFarPoints, numTrials))
    osiFAR = np.zeros((numTrials, numOsiFarPoints))

    veriFarIndex = np.squeeze(np.where(veriFarPoints == reportVeriFar))  # 索引号46
    osiFarIndex = np.squeeze(np.where(osiFarPoints == reportOsiFar))  # 索引号19
    rankIndex = np.squeeze(np.where(rankPoints == reportRank))  # 索引号0

    for t in range(numTrials):
        print('Processing with trail %s ...' % str(t+1))
        idx_list = testIndex[t][0]
        X = np.zeros((len(idx_list), 256))  # 特征向量维度256
        for k in range(len(idx_list)):
            data = Descriptors[np.squeeze(idx_list[k])-1, :]
            X[k, :] = normr(data)
        score = np.dot(X, X.T)

        testLabels = np.zeros(len(idx_list), dtype=np.int)
        for k in range(len(idx_list)):
            testLabels[k] = labels[np.squeeze(idx_list[k])-1]

        VR[t, :], veriFAR[t, :] = EvalROC(score, testLabels, veriFarPoints)

        _, gIdx = ismember(galIndex[t][0], testIndex[t][0])
        _, pIdx = ismember(probIndex[t][0], testIndex[t][0])

        score_sub = np.zeros((len(gIdx), len(pIdx)))
        for i in range(len(gIdx)):
            for j in range(len(pIdx)):
                score_sub[i, j] = score[gIdx[i], pIdx[j]]

        testLabels_gIdx = np.zeros(len(gIdx), dtype=np.int)
        for i in range(len(gIdx)):
            testLabels_gIdx[i] = testLabels[gIdx[i]]

        testLabels_pIdx = np.zeros(len(pIdx), dtype=np.int)
        for i in range(len(pIdx)):
            testLabels_pIdx[i] = testLabels[pIdx[i]]

        DIR[:, :, t], osiFAR[t, :] = OpenSetROC(score_sub, testLabels_gIdx, testLabels_pIdx, osiFarPoints)

        print('Verification:')
        print('\t@ FAR = %s%%: VR = %.4f%%' % (reportVeriFar * 100, VR[t, veriFarIndex] * 100))

        print('Open-set Identification:')
        print('\t@ Rank = %d, FAR = %s%%: DIR = %.4f%%\n' % (reportRank, reportOsiFar * 100, DIR[rankIndex, osiFarIndex, t] * 100))

        del X, score

    meanVerFAR = np.mean(veriFAR, axis=0)
    meanVR = np.mean(VR, axis=0)
    stdVR = np.std(VR, axis=0)
    reportMeanVR = meanVR[veriFarIndex]
    reportStdVR = stdVR[veriFarIndex]

    meanOsiFAR = np.mean(osiFAR, axis=0)
    meanDIR = np.mean(DIR, axis=2)
    stdDIR = np.std(DIR, axis=2)
    reportMeanDIR = meanDIR[rankIndex, osiFarIndex]
    reportStdDIR = stdDIR[rankIndex, osiFarIndex]

    ''' Get the mu - sigma performance measures '''
    fusedVR = (meanVR - stdVR) * 100
    reportVR = (reportMeanVR - reportStdVR) * 100
    fusedDIR = (meanDIR - stdDIR) * 100
    reportDIR = (reportMeanDIR - reportStdDIR) * 100

    ''' Display the benchmark performance '''
    print('Verification:')
    print('\t@ FAR = %s%%: VR = %.2f%%' % (reportVeriFar * 100, reportVR))
    print('\t@ Rank = %d, FAR = %s%%: DIR = %.2f%%.' % (reportRank, reportOsiFar * 100, reportDIR))


if __name__ == '__main__':
    device_id = int(os.getenv('DEVICE_ID'))
    context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target, device_id=device_id)
    extract_features_to_mat(image_dir=args.root_path, list_file=args.img_list, save_path=args.save_path)
