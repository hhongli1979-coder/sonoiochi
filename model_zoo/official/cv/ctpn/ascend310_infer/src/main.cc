/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
 
#include <iostream>
#include <string>
#include <algorithm>
#include <iosfwd>
#include <sys/time.h>
#include <vector>
#include <gflags/gflags.h>
#include <dirent.h>
#include <fstream>

#include "../inc/utils.h"
#include "minddata/dataset/include/execute.h"
#include "minddata/dataset/include/transforms.h"
#include "minddata/dataset/include/vision.h"
#include "minddata/dataset/include/vision_ascend.h"
#include "include/api/types.h"
#include "include/api/model.h"
#include "include/api/serialization.h"
#include "include/api/context.h"

//using namespace cv;
using namespace mindspore;
using namespace mindspore::dataset;
using namespace mindspore::dataset::transforms;
using namespace mindspore::dataset::vision;
using mindspore::dataset::vision::DvppDecodeResizeJpeg;

DEFINE_string(model_path, "", "model path");
DEFINE_string(dataset_path, ".", "dataset path");
DEFINE_int32(input_width, 960, "input width");
DEFINE_int32(input_height, 576, "inputheight");
DEFINE_int32(device_id, 0, "device id");
DEFINE_string(precision_mode, "allow_fp32_to_fp16", "precision mode");
DEFINE_string(op_select_impl_mode, "", "op select impl mode");
DEFINE_string(aipp_path, "./aipp.cfg", "aipp path");
DEFINE_string(device_target, "Ascend310", "device target");

int main(int argc, char **argv) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    if (RealPath(FLAGS_model_path).empty()) {
      std::cout << "Invalid model" << std::endl;
      return 1;
    }
    
    GlobalContext::SetGlobalDeviceTarget(FLAGS_device_target);
    GlobalContext::SetGlobalDeviceID(FLAGS_device_id);
    struct timeval start;
    struct timeval end;
    double startTime_ms;
    double endTime_ms;
    auto graph = Serialization::LoadModel(FLAGS_model_path, ModelType::kMindIR);
    
    Model model((GraphCell(graph)));
    Status ret = model.Build();
    if (ret != kSuccess) {
        std::cout << "EEEEEEEERROR Build failed." << std::endl;
        return 1;
    }
    
    auto all_files = GetAllFiles(FLAGS_dataset_path);
    if (all_files.empty()) {
        std::cout << "ERROR: no input data." << std::endl;
        return 1;
    }

    std::shared_ptr<TensorTransform> decode(new vision::Decode());
    std::shared_ptr<TensorTransform> resize(new vision::Resize({576, 960}));
    std::shared_ptr<TensorTransform> normalize(new vision::Normalize({123.675, 116.28, 103.53}, {58.395, 57.12, 57.375}));
    std::shared_ptr<TensorTransform> hwc2chw(new vision::HWC2CHW());
    std::shared_ptr<TensorTransform> typeCast(new transforms::TypeCast("float16"));
    
    mindspore::dataset::Execute transformDecode(decode);
    mindspore::dataset::Execute transform({resize, normalize, hwc2chw});
    mindspore::dataset::Execute transformCast(typeCast);
    
    std::map<double, double> costTime_map;
    std::map<double, double> preprocessCostTime_map;
    
    size_t size = all_files.size();
    float widthScale, heightScale;
    for (size_t i = 0; i < size; ++i) {
        std::vector<MSTensor> inputs;
        std::vector<MSTensor> outputs;
        
        std::cout << "Start predict input files:" << all_files[i] << std::endl;
        gettimeofday(&start, NULL);
        mindspore::MSTensor image =  ReadFileToTensor(all_files[i]);
        
        ret = transformDecode(image, &image);
        std::vector<int64_t> shape = image.Shape();
        ret = transform(image, &image);
        ret = transformCast(image, &image);
        gettimeofday(&end, NULL);
        startTime_ms = (1.0 * start.tv_sec * 1000000 + start.tv_usec) / 1000;
        endTime_ms = (1.0 * end.tv_sec * 1000000 + end.tv_usec) / 1000;
        preprocessCostTime_map.insert(std::pair<double, double>(startTime_ms, endTime_ms));
        
        heightScale = static_cast<float>(FLAGS_input_height) / shape[0];
        widthScale = static_cast<float>(FLAGS_input_width) / shape[1];
        float imgInfo[4];
        imgInfo[0] = FLAGS_input_height;
        imgInfo[1] = FLAGS_input_width;
        imgInfo[2] = heightScale;
        imgInfo[3] = widthScale;
        size_t size = 16;
        mindspore::MSTensor imgInfoTensor("img_info", DataType::kNumberTypeFloat32, {static_cast<int64_t>(4)}, (void *)imgInfo, size);
        ret = transformCast(imgInfoTensor, &imgInfoTensor);
        
        inputs.emplace_back(image);
        inputs.emplace_back(imgInfoTensor);
        
        //SaveInputData(all_files[i], inputs);
        gettimeofday(&start, NULL);
        ret = model.Predict(inputs, &outputs);
        gettimeofday(&end, NULL);
        if (ret != kSuccess) {
            std::cout << "Predict " << all_files[i] << " failed." << std::endl;
            return 1;
        }
        startTime_ms = (1.0 * start.tv_sec * 1000000 + start.tv_usec) / 1000;
        endTime_ms = (1.0 * end.tv_sec * 1000000 + end.tv_usec) / 1000;
        costTime_map.insert(std::pair<double, double>(startTime_ms, endTime_ms));
        WriteResult(all_files[i], outputs);
    }
    double average = 0.0;
    double preprocessAverage = 0.0;
    int infer_cnt = 0;
    char tmpCh[256] = {0};
    for (auto iter = costTime_map.begin(); iter != costTime_map.end(); iter++) {
        double diff = 0.0;
        diff = iter->second - iter->first;
        average += diff;
        infer_cnt++;
    }
    for (auto iter = preprocessCostTime_map.begin(); iter != preprocessCostTime_map.end(); iter++) {
        double diff = 0.0;
        diff = iter->second - iter->first;
        preprocessAverage += diff;
    }
    average = average/infer_cnt;
    preprocessAverage = preprocessAverage/infer_cnt;

    snprintf(tmpCh, sizeof(tmpCh), "NN inference cost average time: %4.3f ms of infer_count %d\n", average, infer_cnt);
    std::cout << "NN inference cost average time: "<< average << "ms of infer_count " << infer_cnt << std::endl;
    std::string file_name = "./time_Result" + std::string("/test_perform_static.txt");
    std::ofstream file_stream(file_name.c_str(), std::ios::trunc);
    file_stream << tmpCh;
    file_stream.close();
    costTime_map.clear();
  return 0;
}
