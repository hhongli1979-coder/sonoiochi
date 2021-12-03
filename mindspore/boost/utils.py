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
"""Utils of boost"""
import os
import numpy as np
from sklearn.decomposition import PCA
from mindspore.train.serialization import load_checkpoint


def get_pca_mat_path(weight_load_dir, pca_mat_path, n_component):
    """
    get pca mat path.

    Args:
        weight_load_dir (str): The weight(ckpt) file directory to be load.
        pca_mat_path (str): the path to save and load pca mat. if pca_mat_path is None, it will equal to
            weight_load_dir/pca_mat.npy. Default: None.
        n_component (int): pca component.
    """
    if pca_mat_path is not None and os.path.exists(pca_mat_path) and os.path.isfile(pca_mat_path):
        return pca_mat_path

    if weight_load_dir is None or not os.path.exists(weight_load_dir) or not os.path.isdir(weight_load_dir):
        raise ValueError("The weight_load_dir {} is None / not exists / not directory.".format(weight_load_dir))
    param_mat = None
    weight_file_list = os.listdir(weight_load_dir)
    for file in weight_file_list:
        if not file.endswith('.ckpt'):
            continue
        file_path = os.path.join(weight_load_dir, file)
        param_dict = load_checkpoint(file_path)
        param = None
        for ket, value in param_dict.items():
            if param is None:
                param = value.asnumpy().reshape((1, -1))
            else:
                param = np.hstack((param, value.asnumpy().reshape((1, -1))))
        if param_mat is None:
            param_mat = param
        else:
            param_mat = np.vstack((param_mat, param))
    if param_mat.shape[0] < n_component:
        raise ValueError("The samples {} is less than n_component {}.".format(param_mat.shape[0], n_component))
    pca = PCA(n_component)
    pca.fit(param_mat)
    pca_mat = pca.components_
    if pca_mat_path is None or not os.path.exists(os.path.dirname(pca_mat_path)):
        pca_mat_path = os.path.join(weight_load_dir, "pca_mat.npy")
    if os.path.isdir(pca_mat_path):
        pca_mat_path = os.path.join(pca_mat_path, "pca_mat.py")
    np.save(pca_mat_path, pca_mat)
    return pca_mat_path


def load_pca_mat(pca_mat_path):
    """
    load pca mat.

    Args:
        pca_mat_path (str): pca mat file path.
    """
    if not os.path.exists(pca_mat_path):
        raise ValueError("The pca_mat_path {} is not exists.".format(pca_mat_path))
    pca_mat = np.load(pca_mat_path)
    return pca_mat
