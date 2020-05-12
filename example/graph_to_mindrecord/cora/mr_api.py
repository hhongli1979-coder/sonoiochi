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
# ==============================================================================
"""
User-defined API for MindRecord GNN writer.
"""
import csv
import os

# parse args from command line parameter 'graph_api_args'
#     args delimiter is ':'
args = os.environ['graph_api_args'].split(':')
CORA_CONTENT_FILE = args[0]
CORA_CITES_FILE = args[1]

# profile:  (num_features, feature_data_types, feature_shapes)
node_profile = (1, ["int64"], [[-1]])
edge_profile = (0, [], [])


def yield_nodes(task_id=0):
    """
    Generate node data

    Yields:
        data (dict): data row which is dict.
    """
    print("Node task is {}".format(task_id))
    label_types = {}
    label_size = 0
    with open(CORA_CONTENT_FILE) as content_file:
        content_reader = csv.reader(content_file, delimiter=',')
        line_count = 0
        for row in content_reader:
            if line_count == 0:
                line_count += 1
                continue
            node = {'id': int(row[0])}
            if not row[-1] in label_types:
                label_size += 1
                label_types[row[-1]] = label_size
            node['type'] = label_types[row[-1]]
            node['feature_1'] = [int(x) for x in row[1:-1]]
            # print(node['feature_1'])
            yield node
            line_count += 1
        print('Processed {} lines for nodes.'.format(line_count))
        print('label types {}.'.format(label_types))


def yield_edges(task_id=0):
    """
    Generate edge data

    Yields:
        data (dict): data row which is dict.
    """
    print("Edge task is {}".format(task_id))
    with open(CORA_CITES_FILE) as cites_file:
        cites_reader = csv.reader(cites_file, delimiter=',')
        line_count = 0
        for row in cites_reader:
            if line_count == 0:
                line_count += 1
                continue
            edge = {'src_id': int(row[0]), 'dst_id': int(row[1]), 'type': 0}
            yield edge
            line_count += 1
        print('Processed {} lines for edges.'.format(line_count))
