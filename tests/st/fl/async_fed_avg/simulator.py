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

import argparse
import sys
import requests
import flatbuffers
import numpy as np
from mindspore.schema import FeatureMap, RequestAsyncUpdateModel, RequestAsyncGetModel, ResponseAsyncGetModel

parser = argparse.ArgumentParser()
parser.add_argument("--pid", type=int, default=0)
parser.add_argument("--http_ip", type=str, default="10.113.216.106")
parser.add_argument("--http_port", type=int, default=6666)

args, _ = parser.parse_known_args()
pid = args.pid
http_ip = args.http_ip
http_port = args.http_port

str_fl_id = 'oor rox!' + str(pid)

def generate_port():
    return http_port

def build_feature_map(builder, names, lengths):
    if len(names) != len(lengths):
        return None
    feature_maps = []
    np_data = []
    for i, _ in enumerate(names):
        name = names[i]
        length = lengths[i]
        weight_full_name = builder.CreateString(name)
        FeatureMap.FeatureMapStartDataVector(builder, length)
        weight = np.random.rand(length)
        np_data.append(weight)
        for idx in range(length - 1, -1, -1):
            builder.PrependFloat32(weight[idx])
        data = builder.EndVector(length)
        FeatureMap.FeatureMapStart(builder)
        FeatureMap.FeatureMapAddData(builder, data)
        FeatureMap.FeatureMapAddWeightFullname(builder, weight_full_name)
        feature_map = FeatureMap.FeatureMapEnd(builder)
        feature_maps.append(feature_map)
    return feature_maps, np_data

def build_async_update_model(iteration):
    builder_async_update_model = flatbuffers.Builder(1)
    fl_name = builder_async_update_model.CreateString('zpc job')
    fl_id = builder_async_update_model.CreateString(str_fl_id)

    feature_maps, np_data = build_feature_map(builder_async_update_model,
                                              ["conv1.weight", "conv2.weight", "fc1.weight",
                                               "fc2.weight", "fc3.weight", "fc1.bias", "fc2.bias", "fc3.bias"],
                                              [450, 2400, 48000, 10080, 5208, 120, 84, 62])

    RequestAsyncUpdateModel.RequestAsyncUpdateModelStartFeatureMapVector(builder_async_update_model, 1)
    for single_feature_map in feature_maps:
        builder_async_update_model.PrependUOffsetTRelative(single_feature_map)
    feature_map = builder_async_update_model.EndVector(len(feature_maps))

    RequestAsyncUpdateModel.RequestAsyncUpdateModelStart(builder_async_update_model)
    RequestAsyncUpdateModel.RequestAsyncUpdateModelAddFlName(builder_async_update_model, fl_name)
    RequestAsyncUpdateModel.RequestAsyncUpdateModelAddFlId(builder_async_update_model, fl_id)
    RequestAsyncUpdateModel.RequestAsyncUpdateModelAddIteration(builder_async_update_model, iteration)
    RequestAsyncUpdateModel.RequestAsyncUpdateModelAddDataSize(builder_async_update_model, 32)
    RequestAsyncUpdateModel.RequestAsyncUpdateModelAddFeatureMap(builder_async_update_model, feature_map)
    req_async_update_model = RequestAsyncUpdateModel.RequestAsyncUpdateModelEnd(builder_async_update_model)
    builder_async_update_model.Finish(req_async_update_model)
    buf = builder_async_update_model.Output()
    return buf, np_data

def build_async_get_model(iteration):
    builder_async_get_model = flatbuffers.Builder(1)

    RequestAsyncGetModel.RequestAsyncGetModelStart(builder_async_get_model)
    RequestAsyncGetModel.RequestAsyncGetModelAddIteration(builder_async_get_model, iteration)
    req_async_get_model = RequestAsyncGetModel.RequestAsyncGetModelEnd(builder_async_get_model)
    builder_async_get_model.Finish(req_async_get_model)
    buf = builder_async_get_model.Output()
    return buf

weight_name_to_idx = {
    "conv1.weight": 0,
    "conv2.weight": 1,
    "fc1.weight": 2,
    "fc2.weight": 3,
    "fc3.weight": 4,
    "fc1.bias": 5,
    "fc2.bias": 6,
    "fc3.bias": 7,
}

session = requests.Session()
current_iter = 1
url = "http://" + http_ip + ":" + str(generate_port())
np.random.seed(0)
while True:
    url1 = "http://" + http_ip + ":" + str(generate_port()) + '/asyncUpdateModel'
    print("req async update model iteration:", current_iter, ", id:", args.pid)
    sys.stdout.flush()
    async_update_model_buf, async_update_model_np_data = build_async_update_model(current_iter)
    x = session.post(url1, data=async_update_model_buf)
    print("rsp async update model iteration:", current_iter, ", id:", args.pid)
    sys.stdout.flush()

    url2 = "http://" + http_ip + ":" + str(generate_port()) + '/asyncGetModel'
    print("req async get model iteration:", current_iter, ", id:", args.pid)
    sys.stdout.flush()
    x = session.post(url2, data=build_async_get_model(current_iter))
    rsp_async_get_model = ResponseAsyncGetModel.ResponseAsyncGetModel.GetRootAsResponseAsyncGetModel(x.content, 0)
    print("rsp async get model iteration:", current_iter, ", id:", args.pid, rsp_async_get_model.Retcode())
    sys.stdout.flush()
    # for i in range(0, 1):
    #     print(rsp_async_get_model.FeatureMap(i).WeightFullname())
    #     origin = async_update_model_np_data[weight_name_to_idx[rsp_async_get_model.FeatureMap(i).WeightFullname().decode('utf-8')]]
    #     after = rsp_async_get_model.FeatureMap(i).DataAsNumpy()
    #     print("origin", args.pid, origin)
    #     sys.stdout.flush()
    #     print("after", args.pid, after)
    #     sys.stdout.flush()
    #     assert(np.allclose(origin, after, rtol=1e-05, atol=1e-05))
    current_iter = rsp_async_get_model.Iteration()
