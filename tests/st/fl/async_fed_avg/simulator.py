import time
import datetime
import random
import sys
import flatbuffers
import requests
import numpy as np
import mindspore.schema.RequestFLJob
import mindspore.schema.ResponseFLJob
import mindspore.schema.ResponseCode
from mindspore.schema import RequestAsyncUpdateModel, ResponseAsyncUpdateModel, FeatureMap, RequestAsyncGetModel, ResponseAsyncGetModel

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--pid", type=int, default=0)
parser.add_argument("--http_ip", type=str, default="10.113.216.106")
parser.add_argument("--http_port", type=int, default=6666)

args, _ = parser.parse_known_args()
pid = args.pid
http_ip = args.http_ip
http_port = args.http_port

str_fl_id = 'oor rox!' + str(pid)
builder = flatbuffers.Builder(1024)

fl_name = builder.CreateString('zpc job')
fl_id = builder.CreateString(str_fl_id)
iter = 1
data_size = 32
timestamp = builder.CreateString('2020/11/16/19/18')

mindspore.schema.RequestFLJob.RequestFLJobStart(builder)
mindspore.schema.RequestFLJob.RequestFLJobAddFlName(builder, fl_name)
mindspore.schema.RequestFLJob.RequestFLJobAddFlId(builder, fl_id)
mindspore.schema.RequestFLJob.RequestFLJobAddIteration(builder, iter)
mindspore.schema.RequestFLJob.RequestFLJobAddDataSize(builder, data_size)
mindspore.schema.RequestFLJob.RequestFLJobAddTimestamp(builder, timestamp)
fl_job_req = mindspore.schema.RequestFLJob.RequestFLJobEnd(builder)

builder.Finish(fl_job_req)
buf = builder.Output()
print("buf len is ", len(buf))

def generate_port():
    return http_port

def build_feature_map(builder, names, lengths):
    if len(names) != len(lengths):
        return
    feature_maps = []
    np_data = []
    for i in range(0, len(names)):
        name = names[i]
        length = lengths[i]
        weight_full_name = builder.CreateString(name)
        mindspore.schema.FeatureMap.FeatureMapStartDataVector(builder, length)
        weight = np.random.rand(length)
        np_data.append(weight)
        for i in range(length - 1, -1, -1):
        # for i in range(0, length):
            builder.PrependFloat32(weight[i])
        data = builder.EndVector(length)
        FeatureMap.FeatureMapStart(builder)
        FeatureMap.FeatureMapAddData(builder, data)
        FeatureMap.FeatureMapAddWeightFullname(builder, weight_full_name)
        feature_map = mindspore.schema.FeatureMap.FeatureMapEnd(builder)
        feature_maps.append(feature_map)
    return feature_maps, np_data

def build_async_update_model(iter):
    builder_async_update_model = flatbuffers.Builder(1)
    fl_name = builder_async_update_model.CreateString('zpc job')
    fl_id = builder_async_update_model.CreateString(str_fl_id)

    feature_maps, np_data = build_feature_map(builder_async_update_model, ["conv1.weight",
                                                            "conv2.weight",
                                                            "fc1.weight",
                                                            "fc2.weight",
                                                            "fc3.weight",
                                                            "fc1.bias",
                                                            "fc2.bias",
                                                            "fc3.bias"],
                                                           [450,
                                                            2400,
                                                            48000,
                                                            10080,
                                                            5208,
                                                            120,
                                                            84,
                                                            62])

    mindspore.schema.RequestAsyncUpdateModel.RequestAsyncUpdateModelStartFeatureMapVector(builder_async_update_model, 1)
    for single_feature_map in feature_maps:
        builder_async_update_model.PrependUOffsetTRelative(single_feature_map)
    feature_map = builder_async_update_model.EndVector(len(feature_maps))

    mindspore.schema.RequestAsyncUpdateModel.RequestAsyncUpdateModelStart(builder_async_update_model)
    mindspore.schema.RequestAsyncUpdateModel.RequestAsyncUpdateModelAddFlName(builder_async_update_model, fl_name)
    mindspore.schema.RequestAsyncUpdateModel.RequestAsyncUpdateModelAddFlId(builder_async_update_model, fl_id)
    mindspore.schema.RequestAsyncUpdateModel.RequestAsyncUpdateModelAddIteration(builder_async_update_model, iter)
    mindspore.schema.RequestAsyncUpdateModel.RequestAsyncUpdateModelAddDataSize(builder_async_update_model, 32)
    mindspore.schema.RequestAsyncUpdateModel.RequestAsyncUpdateModelAddFeatureMap(builder_async_update_model, feature_map)
    req_async_update_model = mindspore.schema.RequestAsyncUpdateModel.RequestAsyncUpdateModelEnd(builder_async_update_model)
    builder_async_update_model.Finish(req_async_update_model)
    buf = builder_async_update_model.Output()
    return buf, np_data

def build_async_get_model(iter):
    builder_async_get_model = flatbuffers.Builder(1)
    fl_name = builder_async_get_model.CreateString('zpc job')

    RequestAsyncGetModel.RequestAsyncGetModelStart(builder_async_get_model)
    RequestAsyncGetModel.RequestAsyncGetModelAddIteration(builder_async_get_model, iter)
    req_async_get_model = RequestAsyncGetModel.RequestAsyncGetModelEnd(builder_async_get_model)
    builder_async_get_model.Finish(req_async_get_model)
    buf = builder_async_get_model.Output()
    return buf

weight_name_to_idx = {
    "conv1.weight":0,
    "conv2.weight":1,
    "fc1.weight":2,
    "fc2.weight":3,
    "fc3.weight":4,
    "fc1.bias":5,
    "fc2.bias":6,
    "fc3.bias":7,
}

session = requests.Session()
iter = 1
url = "http://" + http_ip + ":" + str(generate_port())
np.random.seed(0)
while True:
    url1 = "http://" + http_ip + ":" + str(generate_port()) + '/asyncUpdateModel'
    print("req async update model iteration:", iter,", id:", args.pid)
    sys.stdout.flush()
    buf, np_data = build_async_update_model(iter)
    x = session.post(url1, data = buf)
    print("rsp async update model iteration:", iter,", id:", args.pid)
    sys.stdout.flush()
    
    url2 = "http://" + http_ip + ":" + str(generate_port()) + '/asyncGetModel'
    print("req async get model iteration:", iter,", id:", args.pid)
    sys.stdout.flush()
    x = session.post(url2, data = build_async_get_model(iter))
    rsp_async_get_model = mindspore.schema.ResponseAsyncGetModel.ResponseAsyncGetModel.GetRootAsResponseAsyncGetModel(x.content, 0)
    print("rsp async get model iteration:", iter,", id:", args.pid, rsp_async_get_model.Retcode())
    sys.stdout.flush()
    # for i in range(0, 1):
    #     print(rsp_async_get_model.FeatureMap(i).WeightFullname())
    #     origin = np_data[weight_name_to_idx[rsp_async_get_model.FeatureMap(i).WeightFullname().decode('utf-8')]]
    #     after = rsp_async_get_model.FeatureMap(i).DataAsNumpy()
    #     print("origin", args.pid, origin)
    #     sys.stdout.flush()
    #     print("after", args.pid, after)
    #     sys.stdout.flush()
    #     assert(np.allclose(origin, after, rtol=1e-05, atol=1e-05))
    iter = rsp_async_get_model.Iteration()
