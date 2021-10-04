/*
 * Copyright (c) 2021.Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <string>
#include "MxBase/Log/Log.h"
#include "MxBase/MemoryHelper/MemoryHelper.h"
#include "MxBase/Tensor/TensorBase/TensorBase.h"
#include "MxStream/StreamManager/MxStreamManager.h"
#include "MxTools/Proto/MxpiDataType.pb.h"
#include<bits/stdc++.h>
#include "MxTools/Proto/MxpiDataTypeDeleter.h"
#include <vector>
namespace {
const int INT32_BYTELEN = 4;
const int FLOAT16_BYTELEN = 2;
const int FLOAT32_BYTELEN = 4;
const int FLOAT64_BYTELEN = 8;

const int FS_BITS = 0x8000;
const int FE_BITS = 0x7c00;
const int FM_BITS = 0x03ff;
const int FS_SHIFT = 16;
const int FE_SHIFT = 10;
const int FM_SHIFT = 13;
const int EXP_SHIFT = 23;
const int FE_BIAS = 0x70;

const int INPUT_NUMS = 2;
const int TEST_NODE_NUMS = 1000;
}
using namespace std;

int node_nums,class_nums;

std::vector<std::string> Split(const std::string& inString, char delimiter)
{
    std::vector<std::string> result;
    if (inString.empty()) {
        return result;
    }

    std::string::size_type fast = 0;
    std::string::size_type slow = 0;
    while ((fast = inString.find_first_of(delimiter, slow)) != std::string::npos) {
        result.push_back(inString.substr(slow, fast - slow));
        slow = inString.find_first_not_of(delimiter, fast);
    }

    if (slow != std::string::npos) {
        result.push_back(inString.substr(slow, fast - slow));
    }

    return result;
}

std::string& Trim(std::string& str)
{
    str.erase(0, str.find_first_not_of(' '));
    str.erase(str.find_last_not_of(' ') + 1);
    return str;
}

std::vector<int32_t> SplitWithRemoveBlank(std::string& str, char rule)
{
    Trim(str);
    std::vector<std::string> strVec = Split(str, rule);
    for (size_t i = 0; i < strVec.size(); i++) {
        strVec[i] = Trim(strVec[i]);
    }
    std::vector<int32_t> res = {};
    for (size_t i = 0; i < strVec.size(); i++) {
        res.push_back(std::stoi(strVec[i]));
    }
    return res;
}

std::string ReadPipelineConfig(std::string &pipelineConfigPath)
{
    std::ifstream file(pipelineConfigPath.c_str(), std::ifstream::binary);
    if (!file) {
        LogError << pipelineConfigPath <<" file is not exists";
        return "";
    }
    file.seekg(0, std::ifstream::end);
    uint32_t fileSize = file.tellg();
    file.seekg(0);
    std::unique_ptr<char[]> data(new char[fileSize]);
    file.read(data.get(), fileSize);
    file.close();
    std::string pipelineConfig(data.get(), fileSize);
    return pipelineConfig;
}

//float恢复为32位
float half_to_float(unsigned short h)
{
  short *ptr;
  int fs, fe, fm, rlt;
  ptr = (short *)&h;
  fs = ((*ptr)&FS_BITS) << FS_SHIFT;
  fe = ((*ptr)&FE_BITS) >> FE_SHIFT;
  fe = fe + FE_BIAS;
  fe = fe << EXP_SHIFT;
  fm = ((*ptr)&FM_BITS) << FM_SHIFT;
  rlt = fs | fe | fm;
  return *((float *)&rlt);
}

void GetTensors(const std::shared_ptr<MxTools::MxpiTensorPackageList> &tensorPackageList, std::vector<MxBase::TensorBase> &tensors) {
//    int size = tensorPackageList->tensorpackagevec(0).tensorvec(0).tensordatasize();
    for (int i = 0; i < tensorPackageList->tensorpackagevec_size(); ++i) {
        for (int j = 0; j < tensorPackageList->tensorpackagevec(i).tensorvec_size(); j++) {
//        cout<<'*'<<tensorPackageList->tensorpackagevec(i).tensorvec_size()<<endl;
            MxBase::MemoryData memoryData = {};
            memoryData.deviceId = tensorPackageList->tensorpackagevec(i).tensorvec(j).deviceid();
            memoryData.type = (MxBase::MemoryData::MemoryType)tensorPackageList
                                  ->tensorpackagevec(i)
                                  .tensorvec(j)
                                  .memtype();
            memoryData.size = (uint32_t)tensorPackageList->tensorpackagevec(i)
                                  .tensorvec(j)
                                  .tensordatasize();
            memoryData.ptrData = (void *)tensorPackageList->tensorpackagevec(i)
                                     .tensorvec(j)
                                     .tensordataptr();
            if (memoryData.type == MxBase::MemoryData::MEMORY_HOST ||
                memoryData.type == MxBase::MemoryData::MEMORY_HOST_MALLOC ||
                memoryData.type == MxBase::MemoryData::MEMORY_HOST_NEW) {
                memoryData.deviceId = -1;
            }
            std::vector<uint32_t> outputShape = {};
            for (int k = 0; k < tensorPackageList->tensorpackagevec(i)
                                    .tensorvec(j)
                                    .tensorshape_size();
                 ++k) {
                outputShape.push_back(
                    (uint32_t)tensorPackageList->tensorpackagevec(i)
                        .tensorvec(j)
                        .tensorshape(k));
            }
            MxBase::TensorBase tmpTensor(
                memoryData, true, outputShape,
                (MxBase::TensorDataType)tensorPackageList->tensorpackagevec(0)
                    .tensorvec(j)
                    .tensordatatype());
            tensors.push_back(tmpTensor);
            class_nums = tensors[0].GetSize();
            node_nums = memoryData.size/FLOAT16_BYTELEN/tensors[0].GetSize();
            cout<<"node_nums="<<node_nums<<endl;
            cout<<"class_nums="<<class_nums<<endl;
        }
    }
}

// This function is only for reading sample txt.
APP_ERROR SendEachProtobuf(std::string STREAM_NAME,int inPluginId, std::vector<float_t> vec, shared_ptr<MxStream::MxStreamManager> &mxStreamManager)
{
    auto dataSize = vec.size() * FLOAT32_BYTELEN;
    auto dataPtr = &vec[0];
    MxBase::MemoryData memorySrc(dataPtr, dataSize, MxBase::MemoryData::MEMORY_HOST_NEW);
    MxBase::MemoryData memoryDst(dataSize, MxBase::MemoryData::MEMORY_HOST_NEW);
    APP_ERROR ret = MxBase::MemoryHelper::MxbsMallocAndCopy(memoryDst, memorySrc);
    if (ret != APP_ERR_OK)
    {
        LogError << "Fail to malloc and copy host memory.";
        return ret;
    }

    auto tensorPackageList = std::shared_ptr<MxTools::MxpiTensorPackageList>(new MxTools::MxpiTensorPackageList, MxTools::g_deleteFuncMxpiTensorPackageList);
    auto tensorPackage = tensorPackageList->add_tensorpackagevec();
    auto tensorVec = tensorPackage->add_tensorvec();
    tensorVec->set_tensordataptr((uint64_t)memoryDst.ptrData);
    tensorVec->set_tensordatasize(dataSize);
    tensorVec->set_tensordatatype(MxBase::TENSOR_DTYPE_FLOAT32);
    tensorVec->set_memtype(MxTools::MXPI_MEMORY_HOST_NEW);
    tensorVec->set_deviceid(0);
    tensorVec->add_tensorshape(1);
    tensorVec->add_tensorshape(vec.size());

    MxStream::MxstProtobufIn dataBuffer;
    ostringstream dataSource;
    dataSource << "appsrc" << inPluginId;

    dataBuffer.key = dataSource.str();
    dataBuffer.messagePtr = static_pointer_cast<google::protobuf::Message>(tensorPackageList);
    vector<MxStream::MxstProtobufIn> dataBufferVec;
    dataBufferVec.push_back(dataBuffer);
    ret = mxStreamManager->SendProtobuf(STREAM_NAME, inPluginId, dataBufferVec);
    return ret;
}


vector<int> get_pred(unsigned short *data)
{
    vector<int> ret;
    int index;
    float temp, hf;
    for(int i=0;i<node_nums;i++)
    {
        temp = half_to_float(data[i*class_nums]);
        index = 0;
        for(int j=1;j<class_nums;j++)
        {
            hf = half_to_float(data[i*class_nums+j]);
            if(temp < hf)
            {
                temp = hf;
                index = j;
            }
        }
        ret.push_back(index);
    }
    return ret;
}

vector<int> get_label(string file)
{
    vector<int> onehots,ret;
    ifstream ifile(file);
    int k;
    for(int i = 0; i < node_nums*class_nums; ++i)
    {
        ifile >> k;
        onehots.push_back(k);
    }
    ifile.close();

    for(int i=0;i<node_nums;i++)
    {
        for(int j=0;j<class_nums;j++)
        {
            if(onehots[i*class_nums+j]==1)
            {
                ret.push_back(j);
                break;
            }
        }
    }
    return ret;
}

float Acc(vector<int> pred, vector<int> label, int test_nodes_num)
{
    int end = pred.size();
    int start = end - test_nodes_num;
    float s = 0;
    for(int i=start;i<end;i++)
    {
        if(pred[i]==label[i])
        s+=1;
    }
    return s/test_nodes_num;
}

int main(int argc, char* argv[])
{
    std::string pipelineConfigPath = "../data/config/gcn_cora.pipeline";
    std::string pipelineConfig = ReadPipelineConfig(pipelineConfigPath);
    if (pipelineConfig == "") {
        return APP_ERR_COMM_INIT_FAIL;
    }
    std::string streamName = "gcn";

    auto mxStreamManager = std::make_shared<MxStream::MxStreamManager>();
    APP_ERROR ret = mxStreamManager->InitManager();
    if (ret != APP_ERR_OK) {
        LogError << GetError(ret) << "Failed to init Stream manager.";
        return ret;
    }
    ret = mxStreamManager->CreateMultipleStreams(pipelineConfig);
    if (ret != APP_ERR_OK) {
        LogError << GetError(ret) << "Failed to create Stream.";
        return ret;
    }
    std::vector<std::string> filePaths = {
            "../data/input/cora/adjacency.txt", "../data/input/cora/feature.txt"
    };

    for (int i = 0; i < INPUT_NUMS; i++) {
        ifstream ifile(filePaths[i]);
        ostringstream buf;
        char ch;
        while (buf && ifile.get(ch)) {buf.put(ch);}
        std::string str = buf.str();
        stringstream ss(str);//初始化
        float x;
        std::vector<float_t> vec;
        while (ss >> x){vec.push_back(x);}
        ret = SendEachProtobuf(streamName,i,vec,mxStreamManager);
    }

    std::vector<std::string> keyVec = {"mxpi_tensorinfer0"};
    std::vector<MxStream::MxstProtobufOut> output = mxStreamManager->GetProtobuf(streamName, 0, keyVec);

    if (output.size() == 0) {
        LogError << "output size is 0";
        return APP_ERR_ACL_FAILURE;
    }
    if (output[0].errorCode != APP_ERR_OK) {
        LogError << "GetProtobuf error. errorCode=" << output[0].errorCode;
        return output[0].errorCode;
    }
    LogInfo << "errorCode=" << output[0].errorCode;
    LogInfo << "key=" << output[0].messageName;
    LogInfo << "value=" << output[0].messagePtr->DebugString();

    auto tensorPackageList = std::static_pointer_cast<MxTools::MxpiTensorPackageList>(output[0].messagePtr);
    vector<MxBase::TensorBase> tensors = {};
    GetTensors(tensorPackageList, tensors);
    void *tensorPtr = tensors[0].GetBuffer();
    std::vector<unsigned int> sp = tensors[0].GetShape();
    unsigned short *ptr = (unsigned short *)tensorPtr;

    vector<int> pred_label = get_pred(ptr);
    vector<int> true_label = get_label("../data/input/cora/label_onehot.txt");
    float accuracy = Acc(pred_label,true_label,TEST_NODE_NUMS);

    cout<<"============================  Infer Result ============================"<<endl;
    cout<<"Infer acc:"<<accuracy<<endl;
    cout<<"======================================================================="<<endl;
    mxStreamManager->DestroyAllStreams();

    return 0;
}