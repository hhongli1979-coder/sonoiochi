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
from mindspore.schema import RequestUpdateModel, ResponseUpdateModel, FeatureMap, RequestGetModel, ResponseGetModel

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--pid", type=int, default=0)
parser.add_argument("--http_ip", type=str, default="10.113.216.106")
parser.add_argument("--http_port", type=int, default=6666)
parser.add_argument("--use_elb", type=bool, default=False)
parser.add_argument("--server_num", type=int, default=1)

args, _ = parser.parse_known_args()
pid = args.pid
http_ip = args.http_ip
http_port = args.http_port
use_elb = args.use_elb
server_num = args.server_num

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
    if not use_elb:
        return http_port
    else:
        port = random.randint(0, 100000) % server_num + http_port
        return port


def build_start_fl_job(iter):
    start_fl_job_builder = flatbuffers.Builder(1024)

    fl_name = start_fl_job_builder.CreateString('zpc job')
    fl_id = start_fl_job_builder.CreateString(str_fl_id)
    data_size = 32
    timestamp = start_fl_job_builder.CreateString('2020/11/16/19/18')

    mindspore.schema.RequestFLJob.RequestFLJobStart(start_fl_job_builder)
    mindspore.schema.RequestFLJob.RequestFLJobAddFlName(start_fl_job_builder, fl_name)
    mindspore.schema.RequestFLJob.RequestFLJobAddFlId(start_fl_job_builder, fl_id)
    mindspore.schema.RequestFLJob.RequestFLJobAddIteration(start_fl_job_builder, iter)
    mindspore.schema.RequestFLJob.RequestFLJobAddDataSize(start_fl_job_builder, data_size)
    mindspore.schema.RequestFLJob.RequestFLJobAddTimestamp(start_fl_job_builder, timestamp)
    fl_job_req = mindspore.schema.RequestFLJob.RequestFLJobEnd(start_fl_job_builder)

    start_fl_job_builder.Finish(fl_job_req)
    buf = start_fl_job_builder.Output()
    return buf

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

def build_update_model(iter):
    builder_update_model = flatbuffers.Builder(1)
    fl_name = builder_update_model.CreateString('zpc job')
    fl_id = builder_update_model.CreateString(str_fl_id)
    timestamp = builder_update_model.CreateString('2020/11/16/19/18')

    feature_maps, np_data = build_feature_map(builder_update_model, ["conv1.weight",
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

    mindspore.schema.RequestUpdateModel.RequestUpdateModelStartFeatureMapVector(builder_update_model, 1)
    for single_feature_map in feature_maps:
        builder_update_model.PrependUOffsetTRelative(single_feature_map)
    feature_map = builder_update_model.EndVector(len(feature_maps))

    mindspore.schema.RequestUpdateModel.RequestUpdateModelStart(builder_update_model)
    mindspore.schema.RequestUpdateModel.RequestUpdateModelAddFlName(builder_update_model, fl_name)
    mindspore.schema.RequestUpdateModel.RequestUpdateModelAddFlId(builder_update_model, fl_id)
    mindspore.schema.RequestUpdateModel.RequestUpdateModelAddIteration(builder_update_model, iter)
    mindspore.schema.RequestUpdateModel.RequestUpdateModelAddFeatureMap(builder_update_model, feature_map)
    mindspore.schema.RequestUpdateModel.RequestUpdateModelAddTimestemp(builder_update_model, timestamp)
    req_update_model = mindspore.schema.RequestUpdateModel.RequestUpdateModelEnd(builder_update_model)
    builder_update_model.Finish(req_update_model)
    buf = builder_update_model.Output()
    return buf, np_data

def build_get_model(iter):
    builder_get_model = flatbuffers.Builder(1)
    fl_name = builder_get_model.CreateString('zpc job')
    timestamp = builder_get_model.CreateString('2020/12/16/19/18')

    RequestGetModel.RequestGetModelStart(builder_get_model)
    RequestGetModel.RequestGetModelAddFlName(builder_get_model, fl_name)
    RequestGetModel.RequestGetModelAddIteration(builder_get_model, iter)
    RequestGetModel.RequestGetModelAddTimestemp(builder_get_model, timestamp)
    req_get_model = RequestGetModel.RequestGetModelEnd(builder_get_model)
    builder_get_model.Finish(req_get_model)
    buf = builder_get_model.Output()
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
    url1 = "http://" + http_ip + ":" + str(generate_port()) + '/startFLJob'
    print("start url is ", url1)
    sys.stdout.flush()
    x = requests.post(url1, data = build_start_fl_job(iter))
    rsp_fl_job = mindspore.schema.ResponseFLJob.ResponseFLJob.GetRootAsResponseFLJob(x.content, 0)
    print("start fl job iteration:", iter,", id:", args.pid)
    sys.stdout.flush()
    while rsp_fl_job.Retcode() != mindspore.schema.ResponseCode.ResponseCode.SUCCEED:
        x = requests.post(url1, data = build_start_fl_job(iter))
        rsp_fl_job = rsp_fl_job = mindspore.schema.ResponseFLJob.ResponseFLJob.GetRootAsResponseFLJob(x.content, 0)
    print("epoch is", rsp_fl_job.FlPlanConfig().Epochs())
    sys.stdout.flush()
    print("weight is", rsp_fl_job.FeatureMap(0).DataAsNumpy(), rsp_fl_job.FeatureMap(0).WeightFullname().decode('utf-8'))
    sys.stdout.flush()

    # time.strftime("%Y/%m/%d,%H:%M:%S",time.localtime(time.time()))
    url2 = "http://" + http_ip + ":" + str(generate_port()) + '/updateModel'
    print("req update model iteration:", iter,", id:", args.pid)
    sys.stdout.flush()
    buf, np_data = build_update_model(iter)
    x = session.post(url2, data = buf)
    # rsp_update_model = mindspore.schema.ResponseUpdateModel.ResponseUpdateModel.GetRootAsResponseUpdateModel(x.content, 0)
    print("rsp update model iteration:", iter,", id:", args.pid)
    sys.stdout.flush()
    url3 = "http://" + http_ip + ":" + str(generate_port()) + '/getModel'
    print("req get model iteration:", iter,", id:", args.pid)
    sys.stdout.flush()
    x = session.post(url3, data = build_get_model(iter))
    rsp_get_model = mindspore.schema.ResponseGetModel.ResponseGetModel.GetRootAsResponseGetModel(x.content, 0)
    print("rsp get model iteration:", iter,", id:", args.pid, rsp_get_model.Retcode())
    sys.stdout.flush()
    while rsp_get_model.Retcode() == mindspore.schema.ResponseCode.ResponseCode.SucNotReady:
        time.sleep(0.1)
        x = session.post(url3, data = build_get_model(iter))
        rsp_get_model = mindspore.schema.ResponseGetModel.ResponseGetModel.GetRootAsResponseGetModel(x.content, 0)
    # for i in range(0, rsp_get_model.FeatureMapLength()):
    for i in range(0, 1):
        print(rsp_get_model.FeatureMap(i).WeightFullname())
        origin = np_data[weight_name_to_idx[rsp_get_model.FeatureMap(i).WeightFullname().decode('utf-8')]]
        after = rsp_get_model.FeatureMap(i).DataAsNumpy()
        print("origin", args.pid, origin)
        sys.stdout.flush()
        print("after", args.pid, after)
        sys.stdout.flush()
        assert(np.allclose(origin, after, rtol=1e-05, atol=1e-05))
    iter += 1