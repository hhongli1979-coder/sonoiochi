# Copyright 2020 Huawei Technologies Co., Ltd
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
"""Decision tree."""
import numpy as np

from math import log
import operator


class DecisionTree:
    def create_random_dataset(self, num):
        """Create a randomly generated dataset."""
        da_label = {0: "no", 1: "yes"}
        dataset = []
        data = []
        for _ in range(num):
            feature = np.random.choice(range(2), 4, replace=True)
            label = np.random.choice(range(2), 1, replace=False)
            feature = feature.tolist()
            if feature not in data:
                data.append(feature)
                label = int(label)
                feature.append(da_label[label])
                dataset.append(feature)

        return dataset

    def cal_shannon_ent(self, dataset):
        data_len = len(dataset)
        lab_dict = {}
        for featVec in dataset:
            cut_lab = featVec[-1]
            if cut_lab not in lab_dict.keys():
                lab_dict[cut_lab] = 0
            lab_dict[cut_lab] += 1

        se = 0.0
        for key in lab_dict:
            prob = float(lab_dict[key]) / data_len
            se -= prob*log(prob, 2)
        return se

    def split_dataset(self, dataset, axis, value):
        ret_data = []
        for feat_vec in dataset:
            if feat_vec[axis] == value:
                red_fea = feat_vec[:axis]
                red_fea.extend(feat_vec[axis+1:])
                ret_data.append(red_fea)
        return ret_data

    def best_feature_to_split(self, dataset):
        fea_num = len(dataset[0]) - 1
        base_ent = self.cal_shannon_ent(dataset)
        best_info = 0.0
        bestFeature = -1
        for i in range(fea_num):
            vals = set([example[i] for example in dataset])
            new_ent = 0.0
            for value in vals:
                sub_dataset = self.split_dataset(dataset, i, value)
                prob = len(sub_dataset) / float(len(dataset))
                new_ent += prob * self.cal_shannon_ent((sub_dataset))
            gain = base_ent - new_ent
            if (gain > best_info):
                best_info = gain
                best_fea = i
        return best_fea

    def majority_cnt(self, class_list):
        class_dict = {}
        for vote in class_list:
            if vote not in class_dict.keys():
                class_dict[vote] = 0
                class_dict[vote] += 1
            class_count = sorted(class_dict.items(), key=operator.itemgetter(1), reverse=True)
            return class_count[0][0]

    def createTree(self, dataset, labels, fea_labels):
        class_list = [example[-1] for example in dataset]
        if class_list.count(class_list[0]) == len(class_list):
            return class_list[0]
        if len(dataset[0]) == 1:
            return self.majority_cnt(class_list)
        best_fea = self.best_feature_to_split(dataset)
        best_label = labels[best_fea]
        fea_labels.append(best_label)
        myTree = {best_label: {}}
        del(labels[best_fea])
        unique_vals = set([example[best_fea] for example in dataset])
        for value in unique_vals:
            myTree[best_label][value] = self.createTree(self.split_dataset(dataset, best_fea, value),
                                                        labels, fea_labels)
        return myTree

    def classify(self, dataset, fea_lab, test_vec):
        first = next(iter(dataset))
        sec_dict = dataset[first]
        fea_idx = fea_lab.index(first)

        for key in sec_dict.keys():
            if test_vec[fea_idx] == key:
                if isinstance(sec_dict[key], dict):
                    cla_lab = self.classify(sec_dict[key], fea_lab, test_vec)
                else:
                    cla_lab = sec_dict[key]
        return cla_lab
