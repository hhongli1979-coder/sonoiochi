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
"""trans class"""

import numpy as np
from mindspore.ops import operations as P
from mindspore import Tensor
import mindspore.common.dtype as mstype


def Record_Box_Map_Times(atom_number, crd, old_crd, box):
    """
    Record Box Map Times
    :param atom_number: int32
    :param crd: [N,3], float32
    :param old_crd: [N,3], float32
    :param box: [3,], float32
    :return:
    box_map_times: [N,3], float32
    """
    box_map_times = np.zeros([atom_number, 3])
    half_box = 0.5 * box
    for i in range(atom_number):
        if (crd[i][0] - old_crd[i][0]) > half_box[0]:
            box_map_times[i][0] = box_map_times[i][0] - 1
        elif (crd[i][0] - old_crd[i][0]) < -half_box[0]:
            box_map_times[i][0] = box_map_times[i][0] + 1

        if (crd[i][1] - old_crd[i][1]) > half_box[1]:
            box_map_times[i][1] = box_map_times[i][1] - 1
        elif (crd[i][1] - old_crd[i][1]) < -half_box[1]:
            box_map_times[i][1] = box_map_times[i][1] + 1

        if (crd[i][2] - old_crd[i][2]) > half_box[2]:
            box_map_times[i][2] = box_map_times[i][2] - 1
        elif (crd[i][2] - old_crd[i][2]) < -half_box[2]:
            box_map_times[i][2] = box_map_times[i][2] + 1
    return box_map_times


def trans(atom_numbers, step, box, crd):
    """transfer crd to angular and radial."""
    old_crd = crd
    box_map_times = Record_Box_Map_Times(atom_numbers, crd, old_crd, box)
    nowarp_crd = box_map_times * box + crd
    nowarp_crd = Tensor(nowarp_crd, mstype.float32)
    radial, angular = P.TransferCrd(0, 129, 129)(nowarp_crd)
    output = P.Concat()((radial, angular))
    output = P.ExpandDims()(output, 0)
    return output
