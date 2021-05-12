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

import numpy as np
import scipy.io
from sklearn.metrics import roc_curve


def compute_cosine_score(feature1, feature2):
    feature1_norm = np.linalg.norm(feature1)
    feature2_norm = np.linalg.norm(feature2)
    score = np.dot(feature1, feature2)/(feature1_norm * feature2_norm)
    return score


def lfw_eval(lightcnn_mat_path, lfw_pairs_mat_path):
    lightcnn_mat = scipy.io.loadmat(lightcnn_mat_path)
    features = lightcnn_mat['features']
    lfw_pairs_mat = scipy.io.loadmat(lfw_pairs_mat_path)
    pos_pair = lfw_pairs_mat['pos_pair']
    neg_pair = lfw_pairs_mat['neg_pair']

    pos_scores = np.zeros(len(pos_pair[1]))
    for i in range(len(pos_pair[1])):
        feat1 = features[pos_pair[0, i]-1, :]
        feat2 = features[pos_pair[1, i]-1, :]
        pos_scores[i] = compute_cosine_score(feat1, feat2)  # 这边可能需要取四位整数
    pos_label = np.ones(len(pos_pair[1]))

    neg_scores = np.zeros(len(neg_pair[1]))
    for i in range(len(neg_pair[1])):
        feat1 = features[neg_pair[0, i]-1, :]
        feat2 = features[neg_pair[1, i]-1, :]
        neg_scores[i] = compute_cosine_score(feat1, feat2)  # 这边可能需要取四位整数
    neg_label = -1 * np.ones(len(neg_pair[1]))

    scores = np.concatenate((pos_scores, neg_scores), axis=0)
    label = np.concatenate((pos_label, neg_label), axis=0)

    fpr, tpr, thresholds = roc_curve(label, scores, pos_label=1)
    res = tpr - (1 - fpr)  # tnr = 1-fpr, eer = where tnr==tpr

    eer = tpr[np.squeeze(np.where(res >= 0))[0]]*100
    far_10 = tpr[np.squeeze(np.where(fpr <= 0.01))[-1]]*100
    far_01 = tpr[np.squeeze(np.where(fpr <= 0.001))[-1]]*100
    far_00 = tpr[np.squeeze(np.where(fpr <= 0.0))[-1]]*100

    print('100%eer:      ', round(eer, 2))
    print('tpr@far=1%:   ', round(far_10, 2))
    print('tpr@far=0.1%: ', round(far_01, 2))
    print('tpr@far=0%:   ', round(far_00, 2))

    # for i in range(len(fpr)):
    #     print(tpr[i], fpr[i])


if __name__ == '__main__':
    lfw_eval(lightcnn_mat_path='mat_save/LightCNN-128bs-74epoch.mat', lfw_pairs_mat_path='src/lfw_pairs.mat')
