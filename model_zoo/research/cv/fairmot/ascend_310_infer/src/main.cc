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

#include <gflags/gflags.h>
#include <sys/time.h>
#include <sys/stat.h>
#include <dirent.h>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <sstream>

#include "../inc/utils.h"
#include "include/api/context.h"
#include "include/api/model.h"
#include "include/api/serialization.h"
#include "include/minddata/dataset/include/execute.h"
#include "include/minddata/dataset/include/vision.h"

namespace ms = mindspore;
namespace ds = mindspore::dataset;
DEFINE_string(fairmot_file, "", "mindir path");
DEFINE_string(image_path, "", "dataset path");
DEFINE_int32(device_id, 0, "device id");

int main(int argc, char** argv) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    auto context = std::make_shared<ms::Context>();
    auto ascend310_info = std::make_shared<ms::Ascend310DeviceInfo>();
    ascend310_info->SetDeviceID(0);
    context->MutableDeviceInfo().push_back(ascend310_info);
    ms::Graph graph;
    std::cout << FLAGS_fairmot_file << std::endl;
    ms::Status ret = ms::Serialization::Load(FLAGS_fairmot_file, ms::ModelType::kMindIR, &graph);
    if (ret != ms::kSuccess) {
        std::cout << "Load model failed." << std::endl;
        return 1;
    }
    ms::Model fairmot;
    fairmot.Build(ms::GraphCell(graph), context);
    std::vector<ms::MSTensor> model_inputs = fairmot.GetInputs();
    if (model_inputs.empty()) {
        std::cout << "Invalid model, inputs is empty." << std::endl;
        return 1;
    }
    std::shared_ptr<ds::TensorTransform> decode(new ds::vision::Decode());
    std::shared_ptr<ds::TensorTransform> normalize(new ds::vision::Normalize({0, 0, 0}, {255, 255, 255}));
    std::shared_ptr<ds::TensorTransform> hwc2chw(new ds::vision::HWC2CHW());
    ds::Execute img_decode({ decode });
    ds::Execute img_nl_trans({ normalize, hwc2chw });
    std::vector<std::string> seqs = { "/MOT20-01", "/MOT20-02", "/MOT20-03", "/MOT20-05"};
    for (const auto& seq : seqs) {
        std::string image_path = FLAGS_image_path+"/train"+seq+"/img1";
        std::vector<std::string> images = GetAllFiles(image_path);
        std::map<double, double> costTime_map;
        for (const auto& image_file : images) {
            struct timeval start;
            struct timeval end;
            double startTime_ms;
            double endTime_ms;
            std::vector<ms::MSTensor> outputs;
            std::vector<ms::MSTensor> inputs;
            std::cout << "Start predict input files:" << image_file << std::endl;
            auto image = ReadFileToTensor(image_file);
            img_decode(image, &image);
            std::vector<int64_t> shape = image.Shape();
            int height = 608;
            int width = 1088;
            float ratio = std::min(static_cast<float>(height) / shape[0], static_cast<float>(width) / shape[1]);
            std::vector<int> new_shape = {static_cast<int>(round(shape[1] * ratio)),
                                          static_cast<int>(round(shape[0] * ratio))};
            float dw = static_cast<float>((width - new_shape[0])) / 2;
            float dh = static_cast<float>((height - new_shape[1])) / 2;
            int top = round(dh - 0.1);
            int bottom = round(dh + 0.1);
            int left = round(dw - 0.1);
            int right = round(dw + 0.1);
            std::shared_ptr<ds::TensorTransform> resize(new ds::vision::Resize({new_shape[1], new_shape[0]}));
            std::shared_ptr<ds::TensorTransform> pad(new ds::vision::Pad({left, top, right, bottom}, {127, 127, 127}));
            ds::Execute img_resize({resize, pad});
            img_resize(image, &image);
            img_nl_trans(image, &image);
            inputs.emplace_back(model_inputs[0].Name(), model_inputs[0].DataType(), model_inputs[0].Shape(),
                                image.Data().get(), image.DataSize());
            gettimeofday(&start, NULL);
            fairmot.Predict(inputs, &outputs);
            gettimeofday(&end, NULL);
            startTime_ms = (1.0 * start.tv_sec * 1000000 + start.tv_usec) / 1000;
            endTime_ms = (1.0 * end.tv_sec * 1000000 + end.tv_usec) / 1000;
            costTime_map.insert(std::pair<double, double>(startTime_ms, endTime_ms));
            WriteResult(image_file, outputs, seq);
        }
        double average = 0.0;
        int inferCount = 0;

        for (auto iter = costTime_map.begin(); iter != costTime_map.end(); iter++) {
            double diff = 0.0;
            diff = iter->second - iter->first;
            average += diff;
            inferCount++;
        }
        average = average / inferCount;
        std::stringstream timeCost;
        timeCost << "NN inference cost average time: " << average << " ms of infer_count " << inferCount << std::endl;
        std::cout << "NN inference cost average time: " << average << "ms of infer_count " << inferCount << std::endl;

        std::string fileName = "./time_Result" + std::string("/test_perform_static.txt");
        std::ofstream fileStream(fileName.c_str(), std::ios::trunc);
        fileStream << timeCost.str();
        fileStream.close();
        costTime_map.clear();
    }
    return 0;
}
