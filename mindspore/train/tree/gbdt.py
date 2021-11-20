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
"""GBDT."""
import numpy as np


class GBDT:
    """GBDT base class."""
    def cal_se(self, dataset):
        """Calculate  squared error."""
        if dataset.shape[0] == 0:
            return 0
        return np.var(dataset[:, -1]) * dataset.shape[0]

    def split_dataset(self, dataset, feature, value):
        """Split dataset."""
        arr1 = dataset[np.nonzero(dataset[:, feature] <= value)[0], :]
        arr2 = dataset[np.nonzero(dataset[:, feature] > value)[0], :]
        return arr1, arr2

    def choose_best_feature(self, dataset):
        """Select the best feature and value."""
        n = dataset.shape[1] - 1
        minErr = np.inf
        bestFeature, bestValue = 0, 0
        for feature in range(n):
            values = set(dataset[:, feature].tolist())
            for value in values:
                arr1, arr2 = self.split_dataset(dataset, feature, value)
                err1 = self.cal_se(arr1)
                err2 = self.cal_se(arr2)
                newErr = err1 + err2
                if newErr < minErr:
                    minErr = newErr
                    bestFeature = feature
                    bestValue = value
        return bestFeature, bestValue

    def cal_mean(self, dataSet):
        """Calculate the average value of the target column of the current node."""
        return np.mean(dataSet[:, -1])

    def create_tree(self, dataSet, max_depth=4):
        """Create a CART regression tree"""
        if len(set(dataSet[:, -1].tolist())) == 1:
            return self.cal_mean(dataSet)
        if max_depth == 1:
            return self.cal_mean(dataSet)
        bestFeature, bestValue = self.choose_best_feature(dataSet)
        mytree = {}
        mytree['FeatureIndex'] = bestFeature
        mytree['FeatureValue'] = bestValue
        lSet, rSet = self.split_dataset(dataSet, bestFeature, bestValue)
        mytree['left'] = self.create_tree(lSet, max_depth - 1)
        mytree['right'] = self.create_tree(rSet, max_depth - 1)

        return mytree

    def predict_by_tree(self, cart_tree, test_data):
        """predict value."""
        if not isinstance(cart_tree, dict):
            return cart_tree
        featureIndex = cart_tree['FeatureIndex']
        featureVal = test_data[featureIndex]
        if featureVal <= cart_tree['FeatureValue']:
            return self.predict_by_tree(cart_tree['left'], test_data)
        elif featureVal > cart_tree['FeatureValue']:
            return self.predict_by_tree(cart_tree['right'], test_data)

    def predict_all_by_tree(self, cart_tree, test_data):
        """predict all value."""
        test_data = np.array(test_data)
        predictions = np.zeros(test_data.shape[0])
        for i in range(test_data.shape[0]):
            predictions[i] = self.predict_by_tree(cart_tree, test_data[i])
        return predictions

    def GBDT_training(self, dataset, num=4):
        """Train GBDT tree."""
        fx_pre = np.mean(dataset[:, -1])
        weak_arr = []
        weak_arr.append(fx_pre)
        targets = dataset[:, -1].copy()
        for i in range(num):
            dataset[:, -1] = targets - fx_pre
            mytree = self.create_tree(dataset)
            weak_arr.append(mytree)
            fx_pre += self.predict_all_by_tree(mytree, dataset[:, : -1])
            loss = np.var(targets - fx_pre) * targets.shape[0]
            print('Iter:%d, Loss: %.6f' % (i + 1, loss))
            if loss == 0:
                break
        return weak_arr

    def predict(self, gbdt_tree, test_data):
        """predict value."""
        test_data = np.array(test_data)
        predict = gbdt_tree[0]
        for cart in gbdt_tree[1:]:
            predict += self.predict_all_by_tree(cart, test_data)
        return predict


