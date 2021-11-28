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

import os
import argparse
import time
import datetime
import random
import sys
import requests
import flatbuffers
import threading
import numpy as np
from schema import (RequestFLJob, ResponseFLJob, ResponseCode,
                    RequestUpdateModel, ResponseUpdateModel,
                    FeatureMap, RequestGetModel, ResponseGetModel)

parser = argparse.ArgumentParser()
parser.add_argument("--pid", type=int, default=0)
parser.add_argument("--thread_count", type=int, default=10)
parser.add_argument("--domain", type=str, default="http://127.0.0.1:6666")
parser.add_argument("--use_elb", type=bool, default=False)
parser.add_argument("--server_num", type=int, default=1)

args, _ = parser.parse_known_args()
pid = args.pid
domain = args.domain
use_elb = args.use_elb
server_num = args.server_num
thread_count = args.thread_count

if not os.path.exists(str(pid)):
    os.mkdir(str(pid))
# str_fl_id = 'fl_lenet_' + str(pid)

server_not_available_rsp = ["The cluster is in safemode.",
                            "The server's training job is disabled or finished."]


def ranstr(num):
    H = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'

    salt = ''
    for i in range(num):
        salt += random.choice(H)

    return salt


def generate_port():
    if not use_elb:
        return http_port
    port = random.randint(0, 100000) % server_num + http_port
    return port


def build_start_fl_job(str_fl_id):
    start_fl_job_builder = flatbuffers.Builder(1024)

    fl_name = start_fl_job_builder.CreateString('adbert')
    fl_id = start_fl_job_builder.CreateString(str_fl_id)
    data_size = 32
    timestamp = start_fl_job_builder.CreateString('2020/11/16/19/18')

    RequestFLJob.RequestFLJobStart(start_fl_job_builder)
    RequestFLJob.RequestFLJobAddFlName(start_fl_job_builder, fl_name)
    RequestFLJob.RequestFLJobAddFlId(start_fl_job_builder, fl_id)
    RequestFLJob.RequestFLJobAddDataSize(start_fl_job_builder, data_size)
    RequestFLJob.RequestFLJobAddTimestamp(start_fl_job_builder, timestamp)
    fl_job_req = RequestFLJob.RequestFLJobEnd(start_fl_job_builder)

    start_fl_job_builder.Finish(fl_job_req)
    buf = start_fl_job_builder.Output()
    return buf


def build_feature_map(builder, names, lengths):
    if len(names) != len(lengths):
        return None
    feature_maps = []
    np_data = []
    for j, _ in enumerate(names):
        name = names[j]
        length = lengths[j]
        weight_full_name = builder.CreateString(name)
        FeatureMap.FeatureMapStartDataVector(builder, length)
        # weight = np.random.rand(length) * 32
        weight = np.ones(length)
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


def build_update_model(iteration, str_fl_id):
    builder_update_model = flatbuffers.Builder(1)
    fl_name = builder_update_model.CreateString('fl_test_job')
    fl_id = builder_update_model.CreateString(str_fl_id)
    timestamp = builder_update_model.CreateString('2020/11/16/19/18')

    '''
    feature_maps, np_data = build_feature_map(builder_update_model,
                                              ["conv1.weight", "conv2.weight", "fc1.weight",
                                               "fc2.weight", "fc3.weight", "fc1.bias", "fc2.bias", "fc3.bias"],
                                              [450, 2400, 48000, 10080, 5208, 120, 84, 62])
    
    '''
    feature_maps, np_data = build_feature_map(builder_update_model,
                                              [
                                                  'albert.encoder.embedding_hidden_mapping_in.weight',
                                                  'albert.encoder.embedding_hidden_mapping_in.bias',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.query.weight',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.query.bias',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.key.weight',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.key.bias',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.value.weight',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.value.bias',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.dense.weight',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.dense.bias',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.layernorm.gamma',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.layernorm.beta',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.ffn.weight',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.ffn.bias',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.ffn_output.weight',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.ffn_output.bias',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.gamma',
                                                  'albert.encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.beta',
                                                  'albert.pooler.weight',
                                                  'albert.pooler.bias',
                                                  # 'classifier.weight',
                                                  # 'classifier.bias',
                                              ],
                                              [
                                                  39936,
                                                  312,
                                                  97344,
                                                  312,
                                                  97344,
                                                  312,
                                                  97344,
                                                  312,
                                                  97344,
                                                  312,
                                                  312,
                                                  312,
                                                  389376,
                                                  1248,
                                                  389376,
                                                  312,
                                                  312,
                                                  312,
                                                  97344,
                                                  312,
                                                  # 1560,
                                                  # 5,
                                              ])

    RequestUpdateModel.RequestUpdateModelStartFeatureMapVector(builder_update_model, 1)
    for single_feature_map in feature_maps:
        builder_update_model.PrependUOffsetTRelative(single_feature_map)
    feature_map = builder_update_model.EndVector(len(feature_maps))

    RequestUpdateModel.RequestUpdateModelStart(builder_update_model)
    RequestUpdateModel.RequestUpdateModelAddFlName(builder_update_model, fl_name)
    RequestUpdateModel.RequestUpdateModelAddFlId(builder_update_model, fl_id)
    RequestUpdateModel.RequestUpdateModelAddIteration(builder_update_model, iteration)
    RequestUpdateModel.RequestUpdateModelAddFeatureMap(builder_update_model, feature_map)
    RequestUpdateModel.RequestUpdateModelAddTimestamp(builder_update_model, timestamp)
    req_update_model = RequestUpdateModel.RequestUpdateModelEnd(builder_update_model)
    builder_update_model.Finish(req_update_model)
    buf = builder_update_model.Output()
    return buf, np_data


def build_get_model(iteration):
    builder_get_model = flatbuffers.Builder(1)
    fl_name = builder_get_model.CreateString('fl_test_job')
    timestamp = builder_get_model.CreateString('2020/12/16/19/18')

    RequestGetModel.RequestGetModelStart(builder_get_model)
    RequestGetModel.RequestGetModelAddFlName(builder_get_model, fl_name)
    RequestGetModel.RequestGetModelAddIteration(builder_get_model, iteration)
    RequestGetModel.RequestGetModelAddTimestamp(builder_get_model, timestamp)
    req_get_model = RequestGetModel.RequestGetModelEnd(builder_get_model)
    builder_get_model.Finish(req_get_model)
    buf = builder_get_model.Output()
    return buf


def datetime_to_timestamp(datetime_obj):
    local_timestamp = time.mktime(datetime_obj.timetuple()) * 1000.0 + datetime_obj.microsecond // 1000.0
    return local_timestamp


'''
weight_to_idx = {
    "conv1.weight": 0,
    "conv2.weight": 1,
    "fc1.weight": 2,
    "fc2.weight": 3,
    "fc3.weight": 4,
    "fc1.bias": 5,
    "fc2.bias": 6,
    "fc3.bias": 7
}
'''
weight_to_idx = {
    'albert.encoder.embedding_hidden_mapping_in.weight': 0,
    'albert.encoder.embedding_hidden_mapping_in.bias': 1,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.query.weight': 2,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.query.bias': 3,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.key.weight': 4,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.key.bias': 5,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.value.weight': 6,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.value.bias': 7,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.dense.weight': 8,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.dense.bias': 9,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.layernorm.gamma': 10,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.layernorm.beta': 11,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.ffn.weight': 12,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.ffn.bias': 13,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.ffn_output.weight': 14,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.ffn_output.bias': 15,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.gamma': 16,
    'albert.encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.beta': 17,
    'albert.pooler.weight': 18,
    'albert.pooler.bias': 19,
    # 'classifier.weight': 20,
    # 'classifier.bias': 21,
}

session = requests.Session()
current_iteration = 1
np.random.seed(0)


def start_fl_job(str_fl_id, f):
    result = {}
    t = threading.currentThread()
    path = os.path.join(str(pid), str(t.getName()))
    with open(path, 'a+') as f:
        iteration = 0
        url = domain + 'startFLJob'
        print("Start fl job url is ", url, flush=True)
        print("Start fl job url is ", url,file=f)

        x = session.post(url, data=build_start_fl_job(str_fl_id))
        if x.text in server_not_available_rsp:
            result['reason'] = "Restart iteration."
            result['next_ts'] = datetime_to_timestamp(datetime.datetime.now()) + 500
            print("Start fl job when safemode.",file=f)
            return result, iteration
        rsp_fl_job = ResponseFLJob.ResponseFLJob.GetRootAsResponseFLJob(x.content, 0)
        iteration = rsp_fl_job.Iteration()
        if rsp_fl_job.Retcode() != ResponseCode.ResponseCode.SUCCEED:
            if rsp_fl_job.Retcode() == ResponseCode.ResponseCode.OutOfTime:
                result['reason'] = "Restart iteration."
                result['next_ts'] = int(rsp_fl_job.NextReqTime().decode('utf-8'))
                print("Start fl job out of time. Next request at ", result['next_ts'], "reason:", rsp_fl_job.Reason(),file=f)
                return result, iteration
            else:
                print("Start fl job failed, return code is ", rsp_fl_job.Retcode(),file=f)
                sys.exit()
        else:
            result['reason'] = "Success"
            result['next_ts'] = 0
            return result, iteration
    f.flush()

def update_model(iteration, str_fl_id, f):
    result = {}
    t = threading.currentThread()
    path = os.path.join(str(pid), str(t.getName()))
    with open(path, 'a+') as f:
        url = domain + 'updateModel'
        print("Update model url:", url, ", iteration:", iteration, flush=True)
        print("Update model url:", url, ", iteration:", iteration,file=f)
        update_model_buf, update_model_np_data = build_update_model(iteration, str_fl_id)
        print("update_model_buf-----len----", len(update_model_buf),file=f)

        x = session.post(url, data=update_model_buf)
        if x.text in server_not_available_rsp:
            result['reason'] = "Restart iteration."
            result['next_ts'] = datetime_to_timestamp(datetime.datetime.now()) + 500
            print("Update model when safemode.",file=f)
            return result, update_model_np_data

        rsp_update_model = ResponseUpdateModel.ResponseUpdateModel.GetRootAsResponseUpdateModel(x.content, 0)
        if rsp_update_model.Retcode() != ResponseCode.ResponseCode.SUCCEED:
            if rsp_update_model.Retcode() == ResponseCode.ResponseCode.OutOfTime:
                result['reason'] = "Restart iteration."
                result['next_ts'] = int(rsp_update_model.NextReqTime().decode('utf-8'))
                print("Update model out of time. Next request at ", result['next_ts'], "reason:", rsp_update_model.Reason(),file=f)
                return result, update_model_np_data
            else:
                print("Update model failed, return code is ", rsp_update_model.Retcode(),file=f)
                sys.exit()
        else:
            result['reason'] = "Success"
            result['next_ts'] = 0
            return result, update_model_np_data

def get_model(iteration, update_model_data, f):
    result = {}
    t = threading.currentThread()
    path = os.path.join(str(pid), str(t.getName()))
    with open(path, 'a+') as f:
        url = domain + 'getModel'
        print("Get model url:", url, ", iteration:", iteration,flush=True)
        print("Get model url:", url, ", iteration:", iteration,file=f)

        while True:
            x = session.post(url, data=build_get_model(iteration))
            if x.text in server_not_available_rsp:
                print("Get model when safemode.",file=f)
                time.sleep(0.5)
                continue

            rsp_get_model = ResponseGetModel.ResponseGetModel.GetRootAsResponseGetModel(x.content, 0)
            ret_code = rsp_get_model.Retcode()
            if ret_code == ResponseCode.ResponseCode.SUCCEED:
                break
            elif ret_code == ResponseCode.ResponseCode.SucNotReady:
                time.sleep(0.5)
                continue
            else:
                print("Get model failed, return code is ", rsp_get_model.Retcode(),file=f)
                sys.exit()

        for i in range(0, 1):
            print(rsp_get_model.FeatureMap(i).WeightFullname(),file=f)
            origin = update_model_data[weight_to_idx[rsp_get_model.FeatureMap(i).WeightFullname().decode('utf-8')]]
            after = rsp_get_model.FeatureMap(i).DataAsNumpy() * 32
            print("Before update model", origin[0:10],file=f)
            print("After get model", after[0:10],file=f)
            sys.stdout.flush()
        f.flush()
        result['reason'] = "Success"
        result['next_ts'] = 0
        f.flush()
    return result


def start_thread_run():
    str_fl_id = ranstr(35)
    t = threading.currentThread()
    while True:
        path = os.path.join(str(pid), str(t.getName()))
        with open(path, 'a+') as f:
            print('Hello World!', file=f)
            result, current_iteration = start_fl_job(str_fl_id, f)
            sys.stdout.flush()
            if result['reason'] == "Restart iteration.":
                current_ts = datetime_to_timestamp(datetime.datetime.now())
                duration = result['next_ts'] - current_ts
                if duration >= 0:
                    time.sleep(duration / 1000)
                continue

            result, update_model_data = update_model(current_iteration, str_fl_id,f)
            sys.stdout.flush()
            if result['reason'] == "Restart iteration.":
                current_ts = datetime_to_timestamp(datetime.datetime.now())
                duration = result['next_ts'] - current_ts
                if duration >= 0:
                    time.sleep(duration / 1000)
                continue

            result = get_model(current_iteration, update_model_data, f)
            sys.stdout.flush()
            if result['reason'] == "Restart iteration.":
                current_ts = datetime_to_timestamp(datetime.datetime.now())
                duration = result['next_ts'] - current_ts
                if duration >= 0:
                    time.sleep(duration / 1000)
                continue

            print("",file=f)
            sys.stdout.flush()


if __name__ == "__main__":
    for i in range(0, thread_count):
        thread = threading.Thread(target=start_thread_run)
        thread.start()
