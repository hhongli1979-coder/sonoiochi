/*
 * Copyright (c) 2021. Huawei Technologies Co., Ltd. All rights reserved.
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

#include "FaceRecognition.h"
#include "MxBase/DeviceManager/DeviceManager.h"
#include "MxBase/Log/Log.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <map>
using namespace MxBase;
using namespace std;
namespace {
    const uint32_t YUV_BYTE_NU = 3;
    const uint32_t YUV_BYTE_DE = 2;
    const uint32_t VPC_H_ALIGN = 2;
	const int emb_size = 256;
}

union Fp32 {
    uint32_t u;
    float f;
};

// liang_函数
vector<int> FaceRecognition::cal_topk(int idx, string str_zj, map<string, vector<string>>zj2jk_pairs, map<string, vector<float>>test_embedding_tot,
vector<vector<float> >dis_embedding_tot_np, map<int,vector<vector<float> > >jk_all_embedding)
{
    vector<int>correct(2, 0);
    vector<int>tot(1, 0);

    vector<string>jk_all = zj2jk_pairs[str_zj];
    vector<float>zj_embedding = test_embedding_tot[str_zj];
    vector<float>mm(dis_embedding_tot_np.size(), 0);
    float mm_max = FLT_MIN;

    for (int i = 0; i < dis_embedding_tot_np.size(); i++) {
        for (int j = 0; j < zj_embedding.size(); j++) {
            mm[i] += zj_embedding[j]*dis_embedding_tot_np[i][j];
        }
        if (mm_max < mm[i]) {
            mm_max = mm[i];
        }
    }
    std::cout << "mm _ max" << mm_max << std::endl;
    vector<float>mm_max_jk_all(jk_all.size(), FLT_MIN);
    float temp = 0;
    for (int k = 0; k < jk_all.size(); k++) {
        vector<float>jk_embedding = test_embedding_tot[jk_all[k]];
        for (int i = 0; i < dis_embedding_tot_np.size(); i++) {
                temp = 0;
                for (int j = 0; j < jk_embedding.size(); j++) {
                    temp += jk_embedding[j]*dis_embedding_tot_np[i][j];
                }
                if (mm_max_jk_all[k] < temp) {
                    mm_max_jk_all[k] = temp;
                }
            }
    }

    tot[0] = jk_all.size();

    for (int i = 0; i < jk_all.size(); i++) {
        vector<float>jk_embedding = test_embedding_tot[jk_all[i]];
        // 22:23
        float similarity = 0;
        for (int i = 0; i < 256; i++) {
            similarity += jk_embedding[i]*zj_embedding[i];
        }
        if (similarity > mm_max) {
            correct[0]++;
        }
        if (similarity > mm_max_jk_all[i]) {
            correct[1]++;
        }
    }
    return correct;
}

void FaceRecognition::l2normalize(vector<vector<float>>& out)
{
     vector<vector<float> >out_o(out.begin(), out.end());

    float epsilon = 1e-12;
    vector<float>out1(out.size(), 0);
    for (int i = 0; i < out_o.size(); i++) {
        for (int j = 0; j < 256; j++) {
            out_o[i][j] = abs(out_o[i][j]);
            out_o[i][j] = pow(out_o[i][j], 2);
            out1[i] += out_o[i][j];
        }
        out1[i] = pow(out1[i], 0.5);
        if (out1[i] < 0 && out1[i] > -epsilon) {
            out1[i] = -epsilon;
        }
        else if (out1[i] >= 0 && out1[i] < epsilon) {
            out1[i] = epsilon;
        }
    }
    for (int i = 0; i < out.size(); i++) {
        for (int j = 0; j < 256; j++) {
            out[i][j] = out[i][j]/out1[i];
        }
    }
}

int FaceRecognition::line_of_txt(string s)
{
    int count = 0;
    ifstream fin( s );  
    string ss;  
    while ( getline(fin, ss) ) {
        count++;
    }
    return count;
}

void FaceRecognition::deal_txt_img(string s, int& count, int batch_img, int out_vector_len, vector<vector<float>>& test_embedding_tot_np, map<string, vector<float>>& test_embedding_tot)
{
    ifstream fin( s );  
    string ss;  
    while ( getline(fin, ss) ) {
        // 读取图片
        int pos = 0;
        for (int i = 0; i < ss.size(); i++) {
            if (ss[i] == ' ') {
                pos = i;
                break;
            }
        }
        string imgPath = ss.substr(0, pos);

        // tensor输入进网络得到out
        vector<vector<float>>out(batch_img, vector<float>(out_vector_len, 1));
	    Process(imgPath, out);


        // out l2正则化
        l2normalize(out);

        // 正则化的结果 存进test_embedding_tot_np
        test_embedding_tot_np[count] = out[0];
        test_embedding_tot[ss] = test_embedding_tot_np[count];

        count++;
    }
}

void FaceRecognition::deal_txt_img_dis(string s, int& count, int batch_img, int out_vector_len, vector<vector<float>>& test_embedding_tot_np, map<string, vector<float>>& test_embedding_tot)
{
    ifstream fin( s );  
    string ss;  
    while ( getline(fin, ss) ) {
        string imgPath = ss;
        // tensor输入进网络得到out
        vector<vector<float>>out(batch_img, vector<float>(out_vector_len, 1));
	    Process(imgPath, out);

        // out l2正则化
        l2normalize(out);

        // 正则化的结果 存进test_embedding_tot_np
        test_embedding_tot_np[count] = out[0];
        test_embedding_tot[ss] = test_embedding_tot_np[count];

        count++;
    }
}

string FaceRecognition::get_lable_num(string s)
{
    int pos = 0;
    for (int i = 0; i < s.size(); i++) {
        if (s[i]==' ') {
            pos = i;
            break;
        }
    }
    return s.substr(pos+1);
}

void FaceRecognition::txt_to_pair(map<string, vector<string>>& zj2jk_pairs, int img_tot_zj, int img_tot_jk, vector<int>& ID_nums, const std::string &zj_list_path, const std::string &jk_list_path)
{
    ifstream zjFile; 
    zjFile.open(zj_list_path);
    string str_zj;
    getline(zjFile, str_zj, '\n');  
    string lable_num = get_lable_num(str_zj);

    ifstream jkFile; 
    jkFile.open(jk_list_path);
    string str_jk;

    int id_nums = 0;
    for (int i = 0; i < img_tot_jk; i++) {
        getline(jkFile, str_jk, '\n');  
        if (lable_num == get_lable_num(str_jk)) {
            id_nums++;
            zj2jk_pairs[str_zj].push_back(str_jk);
        }
        else {
            ID_nums.push_back(id_nums);
            id_nums = 1;
            getline(zjFile, str_zj, '\n');  
            lable_num = get_lable_num(str_zj);
            zj2jk_pairs[str_zj].push_back(str_jk);
        }
    }
    ID_nums.push_back(id_nums);
}

void FaceRecognition::get_jk_all_embedding(vector<int>ID_nums, map<string, vector<float>>test_embedding_tot, map<int, vector<vector<float>>>& jk_all_embedding, const std::string &jk_list_path)
{
    ifstream jkFile; 
    jkFile.open(jk_list_path);
    string str_jk;
    for (int idx = 0; idx < ID_nums.size(); idx++) {
        for (int i = 0; i < ID_nums[idx]; i++) {
            getline(jkFile, str_jk, '\n');
            jk_all_embedding[idx].push_back(test_embedding_tot[str_jk]);
        }
    }
}

APP_ERROR FaceRecognition::Init(const InitParam &initParam)
{
    deviceId_ = initParam.deviceId;
    APP_ERROR ret = MxBase::DeviceManager::GetInstance()->InitDevices();
    if (ret != APP_ERR_OK) {
        LogError << "Init devices failed, ret=" << ret << ".";
        return ret;
    }
    ret = MxBase::TensorContext::GetInstance()->SetContext(initParam.deviceId);
    if (ret != APP_ERR_OK) {
        LogError << "Set context failed, ret=" << ret << ".";
        return ret;
    }
    dvppWrapper_ = std::make_shared<MxBase::DvppWrapper>();
    ret = dvppWrapper_->Init();
    if (ret != APP_ERR_OK) {
        LogError << "DvppWrapper init failed, ret=" << ret << ".";
        return ret;
    }
    model_ = std::make_shared<MxBase::ModelInferenceProcessor>();
    ret = model_->Init(initParam.modelPath, modelDesc_);
    if (ret != APP_ERR_OK) {
        LogError << "ModelInferenceProcessor init failed, ret=" << ret << ".";
        return ret;
    }
    MxBase::ConfigData configData;
    const std::string softmax = initParam.softmax ? "true" : "false";
    const std::string checkTensor = initParam.checkTensor ? "true" : "false";

    configData.SetJsonValue("CLASS_NUM", std::to_string(initParam.classNum));
    configData.SetJsonValue("TOP_K", std::to_string(initParam.topk));
    configData.SetJsonValue("SOFTMAX", softmax);
    configData.SetJsonValue("CHECK_MODEL", checkTensor);

    auto jsonStr = configData.GetCfgJson().serialize();
    std::map<std::string, std::shared_ptr<void>> config;
    config["postProcessConfigContent"] = std::make_shared<std::string>(jsonStr);
    config["labelPath"] = std::make_shared<std::string>(initParam.labelPath);

    post_ = std::make_shared<MxBase::Resnet50PostProcess>();
    ret = post_->Init(config);
    if (ret != APP_ERR_OK) {
        LogError << "Resnet50PostProcess init failed, ret=" << ret << ".";
        return ret;
    }
    return APP_ERR_OK;
}

APP_ERROR FaceRecognition::DeInit()
{
    dvppWrapper_->DeInit();
    model_->DeInit();
    post_->DeInit();
    MxBase::DeviceManager::GetInstance()->DestroyDevices();
    return APP_ERR_OK;
}

APP_ERROR FaceRecognition::ReadImage(const std::string &imgPath, cv::Mat &imageMat)
{
    imageMat = cv::imread(imgPath, cv::IMREAD_COLOR);
    return APP_ERR_OK;
}

APP_ERROR FaceRecognition::ResizeImage(const cv::Mat &srcImageMat, cv::Mat &dstImageMat)
{
    static constexpr uint32_t resizeHeight = 112;
    static constexpr uint32_t resizeWidth = 112;

    cv::resize(srcImageMat, dstImageMat, cv::Size(resizeWidth, resizeHeight));
    return APP_ERR_OK;
}

APP_ERROR FaceRecognition::CVMatToTensorBase(const cv::Mat &imageMat, MxBase::TensorBase &tensorBase)
{
    const uint32_t dataSize =  imageMat.cols *  imageMat.rows * YUV444_RGB_WIDTH_NU;
    MemoryData memoryDataDst(dataSize, MemoryData::MEMORY_DEVICE, deviceId_);
    MemoryData memoryDataSrc(imageMat.data, dataSize, MemoryData::MEMORY_HOST_MALLOC);

    APP_ERROR ret = MemoryHelper::MxbsMallocAndCopy(memoryDataDst, memoryDataSrc);
    if (ret != APP_ERR_OK) {
        LogError << GetError(ret) << "Memory malloc failed.";
        return ret;
    }

    std::vector<uint32_t> shape = {imageMat.rows * YUV444_RGB_WIDTH_NU, static_cast<uint32_t>(imageMat.cols)};
    tensorBase = TensorBase(memoryDataDst, false, shape, TENSOR_DTYPE_UINT8);
    return APP_ERR_OK;
}

APP_ERROR FaceRecognition::Inference(const std::vector<MxBase::TensorBase> &inputs,
                                      std::vector<MxBase::TensorBase> &outputs)
{
    auto dtypes = model_->GetOutputDataType();
    for (size_t i = 0; i < modelDesc_.outputTensors.size(); ++i) {
        std::vector<uint32_t> shape = {};
        for (size_t j = 0; j < modelDesc_.outputTensors[i].tensorDims.size(); ++j) {
            shape.push_back((uint32_t)modelDesc_.outputTensors[i].tensorDims[j]);
        }
        TensorBase tensor(shape, dtypes[i], MemoryData::MemoryType::MEMORY_DEVICE, deviceId_);
        APP_ERROR ret = TensorBase::TensorBaseMalloc(tensor);
        if (ret != APP_ERR_OK) {
            LogError << "TensorBaseMalloc failed, ret=" << ret << ".";
            return ret;
        }
        outputs.push_back(tensor);
    }
    DynamicInfo dynamicInfo = {};
    dynamicInfo.dynamicType = DynamicType::STATIC_BATCH;
    auto startTime = std::chrono::high_resolution_clock::now();
    APP_ERROR ret = model_->ModelInference(inputs, outputs, dynamicInfo);
    auto endTime = std::chrono::high_resolution_clock::now();
    double costMs = std::chrono::duration<double, std::milli>(endTime - startTime).count();// save time
    inferCostTimeMilliSec += costMs;
    if (ret != APP_ERR_OK) {
        LogError << "ModelInference failed, ret=" << ret << ".";
        return ret;
    }
    return APP_ERR_OK;
}

float FaceRecognition::uint6_cov_float(uint16_t value)
{
    const Fp32 magic = { (254U - 15U) << 23 };
    const Fp32 was_infnan = { (127U + 16U) << 23 };
    Fp32 out;
    out.u = (value & 0x7FFFU) << 13;   /* exponent/mantissa bits */
    out.f *= magic.f;                  /* exponent adjust */
    if (out.f >= was_infnan.f)         /* make sure Inf/NaN survive */
    {
        out.u |= 255U << 23;
    }
    out.u |= (value & 0x8000U) << 16;  /* sign bit */
    return out.f;
}


APP_ERROR FaceRecognition::PostProcess(std::vector<MxBase::TensorBase> &tensors,
                                        std::vector<std::vector<float>> &out)
{
    APP_ERROR ret = APP_ERR_OK;
    for (MxBase::TensorBase &input : tensors) {
	    ret = input.ToHost();
	    if (ret != APP_ERR_OK) {
		    std::cout << "----------Error occur!!" << std::endl;
	    }
    }
    auto inputs = tensors;
    if (ret != APP_ERR_OK) {
        LogError << "CheckAndMoveTensors failed. ret=" << ret;
        return ret;
    }
    const uint32_t softmaxTensorIndex = 0;
    auto softmaxTensor = inputs[softmaxTensorIndex];
    auto shape = softmaxTensor.GetShape();
    uint32_t batchSize = shape[0];
    void *softmaxTensorPtr = softmaxTensor.GetBuffer();
    uint32_t topk = 256;
    std::vector<uint32_t> idx = {};
    for (uint32_t j = 0; j < topk; j++) {
        idx.push_back(j);
    }
    std::vector<float> softmax = {};
    for (uint32_t j = 0; j < topk; j++) {
        float value = *((float*)softmaxTensorPtr + 0 * topk + j);
        out[0][j] = value;
    }
    return APP_ERR_OK;
}


// 再添加一个参数 out，传入传出参数
APP_ERROR FaceRecognition::Process(const std::string &imgPath, vector<vector<float>>& out)
{
	std::cout << "processing ---------" << imgPath << std::endl;
	// read image
    cv::Mat imageMat;
    APP_ERROR ret = ReadImage(imgPath, imageMat);
    if (ret != APP_ERR_OK) {
        LogError << "ReadImage failed, ret=" << ret << ".";
        return ret;
    }
	// resize image
    ResizeImage(imageMat, imageMat);
    std::vector<MxBase::TensorBase> inputs = {};
    std::vector<MxBase::TensorBase> outputs = {};
    TensorBase tensorBase;
	// convert to tensor
    ret = CVMatToTensorBase(imageMat, tensorBase);
    if (ret != APP_ERR_OK) {
        LogError << "CVMatToTensorBase failed, ret=" << ret << ".";
        return ret;
    }
    inputs.push_back(tensorBase);
    auto startTime = std::chrono::high_resolution_clock::now();
    // 推理
    ret = Inference(inputs, outputs);
    auto endTime = std::chrono::high_resolution_clock::now();
    double costMs = std::chrono::duration<double, std::milli>(endTime - startTime).count(); // save time
    inferCostTimeMilliSec += costMs;
    if (ret != APP_ERR_OK) {
        LogError << "Inference failed, ret=" << ret << ".";
        return ret;
    }
	// there to new (1, 256) array
    std::vector<std::vector<MxBase::ClassInfo>> BatchClsInfos = {};
	// to postprocess
    ret = PostProcess(outputs, out);
    if (ret != APP_ERR_OK) {
        LogError << "PostProcess failed, ret=" << ret << ".";
        return ret;
    }
    return APP_ERR_OK;
}

APP_ERROR FaceRecognition::main(const std::string &zj_list_path, const std::string &jk_list_path, const std::string &dis_list_path)
{
	// 依次读取zj jk dis中的文件
    string s_zj = zj_list_path;
    string s_jk = jk_list_path;
    string s_dis = dis_list_path;
    // zj+jk的总数
    int img_tot = 0;
    img_tot += line_of_txt(s_zj);
    int img_tot_zj = img_tot;
    img_tot += line_of_txt(s_jk);
    int img_tot_jk = img_tot - img_tot_zj;
    cout << img_tot << endl;
    // out对应的维数，1*256
    int batch_img = 1;
    int out_vector_len = 256;
    // 定义 test_tot_np（根据idx来存储） 用来存储 out
    vector<vector<float> >test_embedding_tot_np(img_tot, vector<float>(out_vector_len, 0));
    // 定义 test_tot（根据label来存储） 用来存储out
    map<string, vector<float> >test_embedding_tot;
    // 对读取到的txt里面的图片 进行处理
    int count = 0;
    std::cout << "-------------------zj--------------------" << std::endl;
    deal_txt_img(s_zj, count, batch_img, out_vector_len, test_embedding_tot_np, test_embedding_tot);
     std::cout << "-------------------jk--------------------" << std::endl;
    deal_txt_img(s_jk,count, batch_img, out_vector_len, test_embedding_tot_np, test_embedding_tot);
    // for dis images
    int dis_img_tot = 0;
    dis_img_tot += line_of_txt(s_dis);
    vector<vector<float> >dis_embedding_tot_np(dis_img_tot, vector<float>(out_vector_len, 0));
    map<string, vector<float> >dis_embedding_tot;
    int dis_count = 0;
    std::cout << "-------------------dis--------------------" << std::endl;
    deal_txt_img_dis(s_dis, dis_count, batch_img, out_vector_len, dis_embedding_tot_np, dis_embedding_tot);
    // step3
    // 得到 zj2jk_pairs
    std::cout << "----------------step 3---------------" << std::endl;
    map<string, vector<string> >zj2jk_pairs;
    vector<int>ID_nums;
    txt_to_pair(zj2jk_pairs, img_tot_zj, img_tot_jk, ID_nums, zj_list_path, jk_list_path);
    std::cout << "----------------step 3 over!!!------------" << std::endl;
    // 进入cal_topk函数
    ifstream zjFile; 
    zjFile.open(zj_list_path);
    string str_zj;
    // 得到jk_all_embedding
    map<int, vector<vector<float> > >jk_all_embedding;
    get_jk_all_embedding(ID_nums, test_embedding_tot, jk_all_embedding, jk_list_path);
    int task_num = 1;
    vector<int>correct(2*task_num, 0);
    vector<int>tot(task_num, 0);
    for (int idx = 0; idx < zj2jk_pairs.size(); idx++) {
        getline(zjFile, str_zj, '\n');
        vector<int>out1;
        out1 = cal_topk(idx, str_zj, zj2jk_pairs, test_embedding_tot, dis_embedding_tot_np, jk_all_embedding);
        correct[0] += out1[0];
        correct[1] += out1[1];
        tot[0] += zj2jk_pairs[str_zj].size();
    }
    string test_set_name = "test_dataset";
    std::cout << "tot[0] is " << tot[0] << std::endl;
    float zj2jk_acc = (float)correct[0]/(float)tot[0];
    float jk2zj_acc = (float)correct[1]/(float)tot[0];
    float avg_acc = (zj2jk_acc + jk2zj_acc) / 2;
    std::cout << " zj2jk_acc---------" << zj2jk_acc << std::endl;
    std::cout << " jk2zj_acc---------" << jk2zj_acc << std::endl;
    std::cout << " avg_acc---------" << avg_acc << std::endl;
}



