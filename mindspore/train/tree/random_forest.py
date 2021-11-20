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
"""Random forest."""
import pickle
import numpy as np

from sklearn.datasets import make_moons, load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from collections import Counter
from collections import defaultdict


class RandomForest:
    def create_dataset(self, label):
        if label == "moon":
            dataset = make_moons()
            data, label = dataset
        elif label == "iris":
            dataset = load_iris()
            data = dataset["data"]
            label = dataset["target"]
        elif label == "cancer":
            dataset = load_breast_cancer()
            data, label = dataset.data, dataset.target
        else:
            raise RuntimeError("unsupoort dataset.")
        label = label.reshape((-1, 1))
        x_train, x_test, y_train, y_test = train_test_split(data, label, test_size=0.2, random_state=6)
        return x_train, x_test, y_train, y_test

    def gini_index(self, dataset):
        dataset = np.array(dataset)
        n = dataset.shape[0]
        if n == 0:
            return 0

        counter = Counter(dataset[:, -1])
        ret = 1.0
        for k, v in counter.items():
            ret -= (v / n) ** 2
        return ret

    def split_gini(self, dataset, idx, threshold):
        left, right = [], []
        n = dataset.shape[0]
        for data in dataset:
            if data[idx] <= threshold:
                left.append(data)
            else:
                right.append(data)
        left, right = np.array(left), np.array(right)
        return left.shape[0] / n * self.gini_index(left) + right.shape[0] / n * self.gini_index(right)

    def split_dataset(self, dataset, idx, thread):
        splitData = defaultdict(list)
        for data in dataset:
            splitData[data[idx] <= thread].append(np.delete(data, idx))
        return list(splitData.values()), list(splitData.keys())

    def get_thresholds(self, dataset, idx):
        new_data = dataset[:, [idx, -1]].tolist()
        new_data = sorted(new_data, key=lambda x: x[0], reverse=True)
        base = new_data[0][1]
        threads = []

        for i in range(1, len(new_data)):
            fea, label = new_data[i]
            if label != base:
                base = label
                threads.append(fea)

        return threads

    def choose_gini_to_split(self, dataset):
        n = len(dataset[0])-1
        bestGini = float('inf')
        feature = -1
        threshold = None
        for i in range(n):
            thresholds = self.get_thresholds(dataset, i)
            for t in thresholds:
                gini = self.split_gini(dataset, i, t)
                if gini < bestGini:
                    bestGini, feature, threshold = gini, i, t
        return feature, threshold

    def create_decision_tree(self, dataset, loss):
        dataset = np.array(dataset)
        counter = Counter(dataset[:, -1])
        if len(counter) == 1:
            return dataset[0, -1]

        if dataset.shape[1] == 1:
            return counter.most_common(1)[0][0]
        if loss == "gini":
            fidx, th = self.choose_gini_to_split(dataset)
        else:
            raise RuntimeError("unsupoort loss.")
        node = {'threshold': th, 'feature': fidx, 'backup': counter.most_common(1)[0][0]}

        split_data, vals = self.split_dataset(dataset, fidx, th)
        for data, val in zip(split_data, vals):
            node[val <= th] = self.create_decision_tree(data, loss)
        return node

    def subtree_classify(self, node, data):
        key = node['feature']
        threshold = node['threshold']
        if (data[key] < threshold) not in node:
            return node['backup']

        if isinstance(node[data[key] < threshold], dict):
            pred = self.subtree_classify(node[data[key] < threshold], data)
        else:
            pred = node[data[key] < threshold]

        if pred is None:
            for key in node:
                if not isinstance(node[key], dict):
                    pred = node[key]
                    break
        return pred

    def subtree_predict(self, node, dataset):
        y_pred = []
        for data in dataset:
            y = self.subtree_classify(node, data)
            y_pred.append(y)
        return np.array(y_pred)

    def get_random_sample(self, x, y, step=2):
        rnd_idx = np.random.choice(range(x.shape[0]), int(x.shape[0] / step), replace=True)
        ft_idx = np.random.choice(range(x.shape[1]), int(x.shape[1] / step), replace=False)
        x_ret = x[rnd_idx][:, ft_idx]
        x_ret = np.hstack((x_ret, y[rnd_idx]))
        ft_idx.sort()
        return x_ret, np.array(ft_idx)

    def predict(self, dataset, trees):
        y_pred = []
        for x in dataset:
            ret = []
            for tree, features in trees:
                ret.append(self.subtree_classify(tree, x[features]))
            ret = Counter(ret)
            y_pred.append(ret.most_common(1)[0][0])
        return np.array(y_pred)

    def store_tree(self, input_tree, filename):
        """save pickle."""
        with open(filename, 'wb') as fw:
            pickle.dump(input_tree, fw)

    def get_tree(self, filename):
        fr = open(filename, 'rb')
        return pickle.load(fr)

    def create_forest(self, x_train, y_train, trees_num, loss):
        subtrees = []
        for i in range(trees_num):
            dataset, features = self.get_random_sample(x_train, y_train)
            node = self.create_decision_tree(dataset, loss)
            subtrees.append((node, features))

        return subtrees

    def cal_accuracy(self, result, label):
        """Calculate accuracy."""
        count = 0
        for i in range(len(result)):
            if result[i] == label[i]:
                count += 1
        accuracy = count / len(result)
        return accuracy
