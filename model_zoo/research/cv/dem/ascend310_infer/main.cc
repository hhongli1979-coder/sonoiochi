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
#include <sys/time.h>
#include <gflags/gflags.h>
#include <dirent.h>
#include <stdlib.h>
#include <iostream>
#include <string>
#include <algorithm>
#include <iosfwd>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>

#include "include/api/model.h"
#include "include/api/context.h"
#include "include/api/types.h"
#include "include/api/serialization.h"
#include "include/dataset/execute.h"
#include "include/dataset/vision.h"

namespace ms = mindspore;
namespace ds = mindspore::dataset;
constexpr auto dem_file = "./model/dem.mindir";
constexpr auto input0_path = "./dem_test_data/test_proto.txt";   // (50, 312)
constexpr auto input1_path = "./dem_test_data/test_cub_googlenet_bn.txt";   // (2933, 1024)
constexpr auto input2_path = "./dem_test_data/testclasses_id.txt";   // (50, )
constexpr auto input3_path = "./dem_test_data/test_labels_cub.txt";   // (2933, )
constexpr auto input4_path = "./dem_test_data/test_cub_att.txt";   // (50, 1024)
constexpr auto device_id = 0;

int kNNClassify(double *newInput, double (*dataSet)[1024], int *labels) {
    // (1024, ), (50， 1024), (50, )
    double squaredDiff[50][1024];
    for (int i = 0; i < 50; i++) {
        for (int j = 0; j < 1024; j++) {
            squaredDiff[i][j] = pow((newInput[j] - dataSet[i][j]), 2);
        }
    }

    double squaredDist[50];
    for (int i = 0; i < 50; i++) {
        double dsum = 0;
        for (int j = 0; j < 1024; j++) {
            dsum += squaredDiff[i][j];
        }
        squaredDist[i] = dsum;
    }

    double distance[50];
    for (int i = 0; i < 50; i++) {
        distance[i] = pow(squaredDist[i], 0.5);
    }

    double min = 1000000;
    int min_index = -1;
    for (int i = 0; i < 50; i++) {
        if (distance[i] < min) {
            min = distance[i];
            min_index = i;
        }
    }
    int voteLabel = labels[min_index];
    return voteLabel;
}

int main(int argc, char **argv) {
    // set context
    auto context = std::make_shared<ms::Context>();
    auto ascend310_info = std::make_shared<ms::Ascend310DeviceInfo>();
    ascend310_info->SetDeviceID(device_id);
    context->MutableDeviceInfo().push_back(ascend310_info);

    // Load MindIR model
    ms::Graph graph;
    ms::Status ret = ms::Serialization::Load(dem_file, ms::ModelType::kMindIR, &graph);
    if (ret != ms::kSuccess) {
        std::cout << "Load model failed." << std::endl;
        return 1;
    }
    // Build model with graph object
    ms::Model dem;
    ret = dem.Build(ms::GraphCell(graph), context);
    if (ret != ms::kSuccess) {
        std::cout << "Build model failed." << std::endl;
        return 1;
    }
    // get model info
    std::vector<ms::MSTensor> model_inputs = dem.GetInputs();
    if (model_inputs.empty()) {
        std::cout << "Invalid model, inputs is empty." << std::endl;
        return 1;
    }

    // load dataset
    ///// test_att /////
    double buffer;
    int test_att_shape1, test_att_shape2;
    std::ifstream myfile0(input0_path);
    if (!myfile0.is_open()) {
        std::cout << "can not open this file0" << std::endl;
        return 0;
    }
    myfile0 >> test_att_shape1;
    myfile0 >> test_att_shape2;
    double (* test_att)[312] = new double[test_att_shape1][312];
    for (int i = 0; i < test_att_shape1; i++) {
        for (int j = 0; j < test_att_shape2; j++) {
            myfile0 >> buffer;
            test_att[i][j] = buffer;
        }
    }
    ///// test_visual /////
    int test_visual_shape1, test_visual_shape2;
    std::ifstream myfile1(input1_path);
    if (!myfile1.is_open()) {
        std::cout << "can not open this file1" << std::endl;
        return 0;
    }
    myfile1 >> test_visual_shape1;
    myfile1 >> test_visual_shape2;
    double (* test_visual)[1024] = new double[test_visual_shape1][1024];
    for (int i = 0; i < test_visual_shape1; i++) {
        for (int j = 0; j < test_visual_shape2; j++) {
            myfile1 >> test_visual[i][j];
        }
    }
    ///// test_id /////
    int test_id_shape1, test_id_shape2;
    std::ifstream myfile2(input2_path);
    if (!myfile2.is_open()) {
        std::cout << "can not open this file2" << std::endl;
        return 0;
    }
    myfile2 >> test_id_shape1;
    myfile2 >> test_id_shape2;
    int test_id[50];
    for (int i = 0; i < test_id_shape1; i++) {
        myfile2 >> test_id[i];
    }
    ///// test_label /////
    int test_label_shape1, test_label_shape2;
    std::ifstream myfile3(input3_path);
    if (!myfile3.is_open()) {
        std::cout << "can not open this file3" << std::endl;
        return 0;
    }
    myfile3 >> test_label_shape1;
    myfile3 >> test_label_shape2;
    int test_label[2933];
    for (int i = 0; i < test_label_shape1; i++) {
        myfile3 >> test_label[i];
    }
    ///// test_cub_att /////
    double test_cub_att[50][1024];
    std::ifstream myfile4(input4_path);
    if (!myfile4.is_open()) {
        std::cout << "can not open this file4" << std::endl;
        return 0;
    }
    for (int i = 0; i < 50; i++) {
        for (int j = 0; j < 1024; j++) {
            myfile4 >> test_cub_att[i][j];
        }
    }

    // compute accuracy
    std::vector<ms::MSTensor> inputs, outputs;
    ms::MSTensor test_att_0("test_att_0", ms::DataType::kNumberTypeFloat32, \
{static_cast<int64_t>(4)}, test_att, 124800);
    inputs.emplace_back(model_inputs[0].Name(), model_inputs[0].DataType(), \
model_inputs[0].Shape(), test_att_0.Data().get(), test_att_0.DataSize());

    std::map<double, double> costTime_map;
    struct timeval start = {0}, timeval end = {0};
    double startTimeMs, endTimeMs;
    gettimeofday(&start, nullptr);
    ret = dem.Predict(inputs, &outputs);
    if (ret != ms::kSuccess) {
        std::cout << "Predict failed." << std::endl;
        return 1;
    }
    int inferCount = test_visual_shape1;
    std::vector<int> outpred;
    for (int i = 0; i < inferCount; i++) {
        double mid[1024];
        for (int j = 0; j < 1024; j++) {
            mid[j] = test_visual[i][j];
        }
        outpred.push_back(kNNClassify(mid, test_cub_att, test_id));
    }
    double sum = 0.0;
    for (int i = 0; i < inferCount; i++) {
        if (outpred[i] == test_label[i]) {
            sum += 1;
        }
    }
    double acc = sum / inferCount;
    std::cout << "Infer_count = " << inferCount << "  Top1 accuracy = " << acc << std::endl;
    gettimeofday(&end, nullptr);

    // time
    startTimeMs = (1.0 * start.tv_sec * 1000000 + start.tv_usec) / 1000;
    endTimeMs = (1.0 * end.tv_sec * 1000000 + end.tv_usec) / 1000;
    costTime_map.insert(std::pair<double, double>(startTimeMs, endTimeMs));
    double sum_time = 0.0;
    for (auto iter = costTime_map.begin(); iter != costTime_map.end(); iter++) {
        sum_time = sum_time + iter->second - iter->first;
    }
    double avg_time = sum_time / inferCount;
    std::cout << "NN inference cost average time: " << avg_time << "ms of infer_count " << inferCount << std::endl;
    costTime_map.clear();
    return 0;
}
