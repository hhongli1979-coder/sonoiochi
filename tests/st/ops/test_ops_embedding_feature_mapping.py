# Copyright 2024 Huawei Technologies Co., Ltd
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
import pytest
import os
import numpy as np
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
import mindspore as ms
from mindspore import Tensor
from mindspore import ops, nn, context


context.set_context(mode=context.GRAPH_MODE,
                    device_target="Ascend", jit_config={"jit_level": 'O2'})


class EmbeddingFeatueMappingV2Net(nn.Cell):
    """
    EmbeddingFeatueMappingV2Net
    """
    def __init__(self):
        super(EmbeddingFeatueMappingV2Net, self).__init__()

    def construct(self, table_name, feature_id, table_total_size, table_actual_size):
        return ops.auto_generate.embedding_feature_mapping_v2(table_name, feature_id,
                                                          table_total_size, table_actual_size)


embedding_feature_mapping_v2_forward_func = EmbeddingFeatueMappingV2Net()


class EmbeddingFeatueMappingTableSizeNet(nn.Cell):
    """
    EmbeddingFeatueMappingTableSizeNet
    """
    def __init__(self, table_name):
        super(EmbeddingFeatueMappingTableSizeNet, self).__init__()
        self.table_name = Tensor(np.array(table_name))

    def construct(self):
        return ops.auto_generate.embedding_feature_mapping_table_size(self.table_name)


class EmbeddingFeatueMappingFindNet(nn.Cell):
    """
    EmbeddingFeatueMappingFindNet
    """
    def __init__(self, table_name):
        super(EmbeddingFeatueMappingFindNet, self).__init__()
        self.table_name = Tensor(np.array(table_name))

    def construct(self, feature_size):
        return ops.auto_generate.embedding_feature_mapping_find(self.table_name, feature_size)


class EmbeddingFeatueMappingExportNet(nn.Cell):
    """
    EmbeddingFeatueMappingExportNet
    """
    def __init__(self, table_name):
        super(EmbeddingFeatueMappingExportNet, self).__init__()
        self.table_name = Tensor(np.array(table_name))

    def construct(self, file_path, feature_id, offset_id, values, embedding_dim):
        return ops.auto_generate.embedding_feature_mapping_export(file_path, self.table_name,
                                                                  feature_id, offset_id, values, embedding_dim)


class EmbeddingFeatueMappingFileSizeNet(nn.Cell):
    """
    EmbeddingFeatueMappingFileSizeNet
    """
    def __init__(self, table_name):
        super(EmbeddingFeatueMappingFileSizeNet, self).__init__()
        self.table_name = Tensor(np.array(table_name))

    def construct(self, file_path, embedding_dim, only_offset_flag=True):
        return ops.auto_generate.embedding_feature_mapping_file_size(file_path, self.table_name, embedding_dim, only_offset_flag)


class EmbeddingFeatueMappingImportNet(nn.Cell):
    """
    EmbeddingFeatueMappingImportNet
    """
    def __init__(self, table_name):
        super(EmbeddingFeatueMappingImportNet, self).__init__()
        self.table_name = Tensor(np.array(table_name))

    def construct(self, file_path, feature_size, embedding_dim, only_offset_flag=True):
        return ops.auto_generate.embedding_feature_mapping_import(file_path, self.table_name, feature_size, embedding_dim, only_offset_flag)


class EmbeddingFeatueMappingInsertNet(nn.Cell):
    """
    EmbeddingFeatueMappingInsertNet
    """
    def __init__(self, table_name):
        super(EmbeddingFeatueMappingInsertNet, self).__init__()
        self.table_name = Tensor(np.array(table_name))

    def construct(self, feature_id, offset_id):
        return ops.auto_generate.embedding_feature_mapping_insert(self.table_name, feature_id, offset_id)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
def test_embedding_feature_mapping_test():
    """
    Feature: Ops
    Description: test FeatureMapping
    Expectation: expect correct result.
    """
    table_name = "00001"
    feature_id = Tensor([1], ms.int64)
    table_total_size = (2,)
    table_actual_size = (2,)
    offset_id = embedding_feature_mapping_v2_forward_func(table_name, feature_id,
                                                          table_total_size, table_actual_size)
    print(f"embedding_feature_mapping_v2_forward_func offset_id: {offset_id}")

    table_name = ["0001", "0002"]
    embedding_feature_mapping_table_size_forward_func = EmbeddingFeatueMappingTableSizeNet(table_name)
    feature_size = embedding_feature_mapping_table_size_forward_func()
    print(f"embedding_feature_mapping_table_size_forward_func feature_size: {feature_size}")

    feature_id_list = []
    offset_id_list = []
    for i in range(len(table_name)):
        embedding_feature_mapping_find_forward_func = EmbeddingFeatueMappingFindNet(table_name[i:i+1])
        feature_id, offset_id = embedding_feature_mapping_find_forward_func(feature_size[i:i+1])
        feature_id_list.append(feature_id)
        offset_id_list.append(offset_id)
    print(f"embedding_feature_mapping_find_forward_func feature_id: {feature_id_list}, offset_id: {offset_id_list}")

    file_path = os.path.join(os.getcwd(), "embedding")
    values = Tensor(0, ms.float32)
    embedding_dim = [10, 20]
    embedding_feature_mapping_export_forward_func = EmbeddingFeatueMappingExportNet(table_name)
    embedding_feature_mapping_export_forward_func(file_path, feature_id_list, offset_id_list, values, embedding_dim)


    embedding_feature_mapping_file_size_forward_func = EmbeddingFeatueMappingFileSizeNet(table_name)
    feature_size = embedding_feature_mapping_file_size_forward_func(file_path, embedding_dim, True)
    print(f"embedding_feature_mapping_file_size_forward_func feature_size: {feature_size}")

    feature_id_list = []
    offset_id_list = []
    values_list = []
    for i in range(len(table_name)):
        embedding_feature_mapping_import_forward_func = EmbeddingFeatueMappingImportNet(table_name[i:i+1])
        feature_id, offset_id, values = embedding_feature_mapping_import_forward_func(file_path, 
                                                                                      feature_size[i:i+1], embedding_dim[i:i+1])
        feature_id_list.append(feature_id)
        offset_id_list.append(offset_id)
        values_list.append(values)
    print(f"embedding_feature_mapping_import_forward_func feature_id: {feature_id_list}, offset_id: {offset_id_list}, values: {values_list}")

    embedding_feature_mapping_insert_forward_func = EmbeddingFeatueMappingInsertNet(table_name)
    embedding_feature_mapping_insert_forward_func(feature_id_list, offset_id_list)
