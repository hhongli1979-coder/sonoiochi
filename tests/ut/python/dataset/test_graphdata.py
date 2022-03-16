# Copyright 2020-2022 Huawei Technologies Co., Ltd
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
# ==============================================================================
import pytest
import numpy as np
import mindspore.dataset as ds
from mindspore import log as logger
from mindspore.dataset.engine import SamplingStrategy
from mindspore.dataset.engine import OutputFormat
from util import RandomBatchedSampler
from util import GNNGraphDataset

DATASET_FILE = "../data/mindrecord/testGraphData/testdata"
SOCIAL_DATA_FILE = "../data/mindrecord/testGraphData/sns"


def test_graphdata_getfullneighbor():
    """
    Feature: GraphData
    Description: Test GraphData get_all_neighbors
    Expectation: Output's shape is equal to the expected output's shape
    """
    logger.info('test get all neighbors.\n')
    g = ds.GraphData(DATASET_FILE, 2)
    nodes = g.get_all_nodes(1)
    assert len(nodes) == 10
    neighbor = g.get_all_neighbors(nodes, 2)
    assert neighbor.shape == (10, 6)
    row_tensor = g.get_node_feature(neighbor.tolist(), [2, 3])
    assert row_tensor[0].shape == (10, 6)


def test_graphdata_getallneighbors_special_format():
    """
    Feature: GraphData
    Description: Test GraphData get_all_neighbors with special format
    Expectation: Output's shape is equal to the expected output's shape
    """
    logger.info('test get all neighbors with special format.\n')
    g = ds.GraphData(DATASET_FILE, 2)
    nodes = g.get_all_nodes(1)
    assert len(nodes) == 10

    neighbor_coo = g.get_all_neighbors(nodes, 2, OutputFormat.COO)
    assert neighbor_coo.shape == (20, 2)

    offset_table, neighbor_csr = g.get_all_neighbors(nodes, 2, OutputFormat.CSR)
    assert offset_table.shape == (10,)
    assert neighbor_csr.shape == (20,)


def test_graphdata_getnodefeature_input_check():
    """
    Feature: GraphData
    Description: Test GraphData get_node_feature input check
    Expectation: Error is raised as expected
    """
    logger.info('test getnodefeature input check.\n')
    g = ds.GraphData(DATASET_FILE)
    with pytest.raises(TypeError):
        input_list = [1, [1, 1]]
        g.get_node_feature(input_list, [1])

    with pytest.raises(TypeError):
        input_list = [[1, 1], 1]
        g.get_node_feature(input_list, [1])

    with pytest.raises(TypeError):
        input_list = [[1, 1], [1, 1, 1]]
        g.get_node_feature(input_list, [1])

    with pytest.raises(TypeError):
        input_list = [[1, 1, 1], [1, 1]]
        g.get_node_feature(input_list, [1])

    with pytest.raises(TypeError):
        input_list = [[1, 1], [1, [1, 1]]]
        g.get_node_feature(input_list, [1])

    with pytest.raises(TypeError):
        input_list = [[1, 1], [[1, 1], 1]]
        g.get_node_feature(input_list, [1])

    with pytest.raises(TypeError):
        input_list = [[1, 1], [1, 1]]
        g.get_node_feature(input_list, 1)

    with pytest.raises(TypeError):
        input_list = [[1, 0.1], [1, 1]]
        g.get_node_feature(input_list, 1)

    with pytest.raises(TypeError):
        input_list = np.array([[1, 0.1], [1, 1]])
        g.get_node_feature(input_list, 1)

    with pytest.raises(TypeError):
        input_list = [[1, 1], [1, 1]]
        g.get_node_feature(input_list, ["a"])

    with pytest.raises(TypeError):
        input_list = [[1, 1], [1, 1]]
        g.get_node_feature(input_list, [1, "a"])


def test_graphdata_getsampledneighbors():
    """
    Feature: GraphData
    Description: Test GraphData get_sampled_neighbors
    Expectation: Output's shape is equal to the expected output's shape
    """
    logger.info('test get sampled neighbors.\n')
    g = ds.GraphData(DATASET_FILE, 1)
    edges = g.get_all_edges(0)
    nodes = g.get_nodes_from_edges(edges)
    assert len(nodes) == 40
    neighbor = g.get_sampled_neighbors(
        np.unique(nodes[0:21, 0]), [2, 3], [2, 1], SamplingStrategy.RANDOM)
    assert neighbor.shape == (10, 9)
    neighbor = g.get_sampled_neighbors(
        np.unique(nodes[0:21, 0]), [2, 3], [2, 1], SamplingStrategy.EDGE_WEIGHT)
    assert neighbor.shape == (10, 9)


def test_graphdata_getnegsampledneighbors():
    """
    Feature: GraphData
    Description: Test GraphData get_neg_sampled_neighbors
    Expectation: Output's shape is equal to the expected output's shape
    """
    logger.info('test get negative sampled neighbors.\n')
    g = ds.GraphData(DATASET_FILE, 2)
    nodes = g.get_all_nodes(1)
    assert len(nodes) == 10
    neighbor = g.get_neg_sampled_neighbors(nodes, 5, 2)
    assert neighbor.shape == (10, 6)


def test_graphdata_graphinfo():
    """
    Feature: GraphData
    Description: Test GraphData graph_info
    Expectation: Output is equal to the expected output
    """
    logger.info('test graph info.\n')
    g = ds.GraphData(DATASET_FILE, 2)
    graph_info = g.graph_info()
    assert graph_info['node_type'] == [1, 2]
    assert graph_info['edge_type'] == [0]
    assert graph_info['node_num'] == {1: 10, 2: 10}
    assert graph_info['edge_num'] == {0: 40}
    assert graph_info['node_feature_type'] == [1, 2, 3, 4]
    assert graph_info['edge_feature_type'] == [1, 2]


def test_graphdata_generatordataset():
    """
    Feature: GraphData
    Description: Test GraphData with GeneratorDataset
    Expectation: Output is equal to the expected output
    """
    logger.info('test generator dataset.\n')

    # reduce memory required by disabling the shm optimization
    mem_original = ds.config.get_enable_shared_mem()
    ds.config.set_enable_shared_mem(False)

    g = ds.GraphData(DATASET_FILE)
    batch_num = 2
    edge_num = g.graph_info()['edge_num'][0]
    out_column_names = ["neighbors", "neg_neighbors", "neighbors_features", "neg_neighbors_features"]
    dataset = ds.GeneratorDataset(
        source=GNNGraphDataset(g, batch_num, sampler=RandomBatchedSampler(edge_num, batch_num)),
        column_names=out_column_names,
        num_parallel_workers=4, num_samples=edge_num // batch_num)
    dataset = dataset.repeat(2)
    itr = dataset.create_dict_iterator(num_epochs=1, output_numpy=True)
    i = 0
    for data in itr:
        assert data['neighbors'].shape == (2, 7)
        assert data['neg_neighbors'].shape == (6, 7)
        assert data['neighbors_features'].shape == (2, 7)
        assert data['neg_neighbors_features'].shape == (6, 7)
        i += 1
    assert i == 40

    ds.config.set_enable_shared_mem(mem_original)


def test_graphdata_randomwalkdefault():
    """
    Feature: GraphData
    Description: Test GraphData random_walk with default step hyper parameters and default_node parameter
    Expectation: Output's shape is equal to the expected output's shape
    """
    logger.info('test randomwalk with default parameters.\n')
    g = ds.GraphData(SOCIAL_DATA_FILE, 1)
    nodes = g.get_all_nodes(1)
    assert len(nodes) == 33

    meta_path = [1 for _ in range(39)]
    walks = g.random_walk(nodes, meta_path)
    assert walks.shape == (33, 40)


def test_graphdata_randomwalk():
    """
    Feature: GraphData
    Description: Test GraphData random_walk with given parameters
    Expectation: Output's shape is equal to the expected output's shape
    """
    logger.info('test random walk with given parameters.\n')
    g = ds.GraphData(SOCIAL_DATA_FILE, 1)
    nodes = g.get_all_nodes(1)
    assert len(nodes) == 33

    meta_path = [1 for _ in range(39)]
    walks = g.random_walk(nodes, meta_path, 2.0, 0.5, -1)
    assert walks.shape == (33, 40)


def test_graphdata_getedgefeature():
    """
    Feature: GraphData
    Description: Test GraphData get_edge_feature
    Expectation: Output's shape is equal to the expected output's shape
    """
    logger.info('test get_edge_feature.\n')
    g = ds.GraphData(DATASET_FILE)
    edges = g.get_all_edges(0)
    features = g.get_edge_feature(edges, [1, 2])
    assert features[0].shape == (40,)
    assert features[1].shape == (40,)


def test_graphdata_getedgefeature_invalidcase():
    """
    Feature: GraphData
    Description: Test GraphData get_edge_feature with invalid edge id
    Expectation: Should return 0 for those invalid edge id in correct index
    """
    logger.info('test get_edge_feature.\n')
    g = ds.GraphData(DATASET_FILE)
    edges = g.get_all_edges(0)
    edges[-6] = -1
    features = g.get_edge_feature(edges, [1, 2])
    assert features[0].shape == (40,)
    assert features[1].shape == (40,)
    assert features[0][-6] == 0
    assert features[1][-6] == 0.


def test_graphdata_getnodefeature_invalidcase():
    """
    Feature: GraphData
    Description: Test GraphData get_node_feature with invalid node id
    Expectation: Should return 0 for those invalid node id in correct index
    """
    logger.info('test get_node_feature.\n')
    g = ds.GraphData(DATASET_FILE)
    nodes = g.get_all_nodes(node_type=1)
    nodes[5] = -1
    features = g.get_node_feature(node_list=nodes, feature_types=[2, 3])
    assert features[0].shape == (10,)
    assert features[1].shape == (10,)
    assert features[0][5] == 0.
    assert features[1][5] == 0


def test_graphdata_getedgesfromnodes():
    """
    Feature: GraphData
    Description: Test GraphData get_edges_from_nodes
    Expectation: Output is equal to the expected output
    """
    logger.info('test get_edges_from_nodes\n')
    g = ds.GraphData(DATASET_FILE)

    nodes_pair_list = [(101, 201), (103, 207), (204, 105), (108, 208), (110, 210), (210, 110)]
    edges = g.get_edges_from_nodes(node_list=nodes_pair_list)
    assert edges.tolist() == [1, 9, 31, 17, 20, 40]


if __name__ == '__main__':
    test_graphdata_getfullneighbor()
    test_graphdata_getnodefeature_input_check()
    test_graphdata_getsampledneighbors()
    test_graphdata_getnegsampledneighbors()
    test_graphdata_graphinfo()
    test_graphdata_generatordataset()
    test_graphdata_randomwalkdefault()
    test_graphdata_randomwalk()
    test_graphdata_getedgefeature()
    test_graphdata_getedgesfromnodes()
    test_graphdata_getnodefeature_invalidcase()
    test_graphdata_getedgefeature_invalidcase()
