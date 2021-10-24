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
"""Test tree train."""
import numpy as np

from mindspore.train.tree.gbdt import GBDT
from mindspore.train.tree.random_forest import RandomForest
from mindspore.train.tree.decision_tree import DecisionTree


def test_random_forest():
    """
    Feature: Test random forest
    Description: Test random forest
    Expectation: accuracy is error
    """
    random_forest = RandomForest()
    x_train, x_test, y_train, y_test = random_forest.create_dataset("cancer")
    # train
    #forest = random_forest.create_forest(x_train, y_train, trees_num=20, loss="gini")
    #random_forest.store_tree(forest, 'forest.txt')
    forest = random_forest.get_tree("forest_82.txt")

    # predict
    train_res = random_forest.predict(x_train, forest)
    test_res = random_forest.predict(x_test, forest)
    # label
    train_label = [i[0] for i in y_train.tolist()]
    train_acc = random_forest.cal_accuracy(train_res, train_label)
    assert train_acc > 0.8

    test_label = [i[0]for i in y_test.tolist()]
    test_acc = random_forest.cal_accuracy(test_res, test_label)
    assert test_acc > 0.7
    print("predict random forest end.")


def test_gbdt():
    """
    Feature: Test gbdt
    Description: Test gbdt
    Expectation: accuracy is error
    """
    dataset = np.array([[1, 5.56],
                        [2, 5.70],
                        [3, 5.91],
                        [4, 6.40],
                        [5, 6.80],
                        [6, 7.05],
                        [7, 8.90],
                        [8, 8.70],
                        [9, 9.00],
                        [10, 9.05]])

    gbdt_tree = GBDT()
    mytree = gbdt_tree.create_tree(dataset)
    gbdt = gbdt_tree.GBDT_training(dataset)
    result = gbdt_tree.predict(gbdt, [[8], [5]])
    print("result: ", result)


def create_dataset():
    dataset = [[0, 0, 0, 0, 'no'],
               [0, 0, 0, 1, 'no'],
               [0, 1, 0, 1, 'yes'],
               [0, 1, 1, 0, 'yes'],
               [0, 0, 0, 0, 'no'],
               [1, 0, 0, 0, 'no'],
               [1, 0, 0, 1, 'no'],
               [1, 1, 1, 1, 'yes'],
               [1, 0, 1, 2, 'yes'],
               [1, 0, 1, 2, 'yes'],
               [2, 0, 1, 2, 'yes'],
               [2, 0, 1, 1, 'yes'],
               [2, 1, 0, 1, 'yes'],
               [2, 1, 0, 2, 'yes'],
               [2, 0, 0, 0, 'no']]
    labels = ['age', 'work', 'house', 'credit']
    return dataset, labels


def test_decision_tree():
    """
    Feature: Test decision tree
    Description: Test decision tree
    Expectation: accuracy is error
    """
    decision_tree = DecisionTree()
    dataset, labels = create_dataset()
    fea_labels = []
    tree = decision_tree.createTree(dataset, labels, fea_labels)
    print(tree)
    test_vec = [0, 1]
    result = decision_tree.classify(tree, fea_labels, test_vec)
    assert result == "yes"
