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
#include <iostream>
#include <string>
#include <algorithm>
#include <iosfwd>
#include <vector>
#include <fstream>

#include "../inc/utils.h"
#include "include/dataset/execute.h"
#include "include/dataset/transforms.h"
#include "include/dataset/vision.h"
#include "include/dataset/vision_ascend.h"
#include "include/api/types.h"
#include "include/api/model.h"
#include "include/api/serialization.h"
#include "include/api/context.h"

using mindspore::Serialization;
using mindspore::Model;
using mindspore::Context;
using mindspore::Status;
using mindspore::ModelType;
using mindspore::Graph;
using mindspore::GraphCell;
using mindspore::kSuccess;
using mindspore::MSTensor;
using mindspore::DataType;
using mindspore::dataset::Execute;
using mindspore::dataset::TensorTransform;
using mindspore::dataset::vision::Decode;
using mindspore::dataset::vision::Resize;
using mindspore::dataset::vision::Normalize;
using mindspore::dataset::vision::HWC2CHW;


DEFINE_string(mindir_path, "", "model path");
DEFINE_string(dataset_path, "", "dataset path");
DEFINE_int32(device_id, 0, "device id");
DEFINE_string(mode, "", "train or test");

int main(int argc, char **argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);


  Model model;


  std::vector<MSTensor> model_inputs;
   if (RealPath(FLAGS_mindir_path).empty()) {
    std::cout << "Invalid mindir" << std::endl;
    return -1;
  }

  auto context = std::make_shared<Context>();
  auto ascend310 = std::make_shared<mindspore::Ascend310DeviceInfo>();
  ascend310->SetDeviceID(FLAGS_device_id);
  context->MutableDeviceInfo().push_back(ascend310);
  mindspore::Graph graph;
  Serialization::Load(FLAGS_mindir_path, ModelType::kMindIR, &graph);

  Status ret = model.Build(GraphCell(graph), context);
  if (ret != kSuccess) {
    std::cout << "ERROR: Build failed." << std::endl;
    return -1;
  }

  model_inputs = model.GetInputs();
  if (model_inputs.empty()) {
    std::cout << "Invalid model, inputs is empty." << std::endl;
    return -1;
  }



  std::map<double, double> costTime_map;
  struct timeval start = {0};
  struct timeval end = {0};
  double startTimeMs;
  double endTimeMs;

  std::cout << "id"<< FLAGS_device_id<< "mindir"<< FLAGS_mindir_path<<"dataset" <<FLAGS_dataset_path << std::endl;
  auto input0_files = GetAllFiles(FLAGS_dataset_path);//输入目录是：./preprocess_Result/test_data，里面有100个文件
  if (input0_files.empty()) {
    std::cout << "ERROR: no input data." << std::endl;
    return 1;
  }
  size_t size = input0_files.size();//这里的值是 100批 = 10000张图 / （100张/批）
  std::cout << "input0_files.size() " << size << std::endl;
  for (size_t i = 0; i < size; ++i) {
    std::vector<MSTensor> inputs;
    std::vector<MSTensor> outputs;
    std::cout << "Start predict input files:" << input0_files[i] <<std::endl;
    auto input0 = ReadFileToTensor(input0_files[i]);//这里的input0是一个tensor，从图片中读取而得到，然后会被inputs变量所接收。
    //我怀疑模型model_input的输入size （100,3,32,32）= 307200和此处直接从图片中用c语言读出来的input的size （100,3,32,32）* 4= 1228800个字节不一致
    std::cout << "input0.DataSize(): " << input0.DataSize() << std::endl;
    std::cout << "name:" << model_inputs[0].Name() << std::endl;
    inputs.emplace_back(model_inputs[0].Name(), model_inputs[0].DataType(), model_inputs[0].Shape(),
                        input0.Data().get(), input0.DataSize());

    gettimeofday(&start, nullptr);
    Status ret = model.Predict(inputs, &outputs);//这里的outputs大小为 1 * 14336 * 400, 但应当是1 * 14336 * 500
    gettimeofday(&end, nullptr);
    if (ret != kSuccess) {
      std::cout << "Predict " << input0_files[i] << " failed." << std::endl;
      return 1;
    }
    startTimeMs = (1.0 * start.tv_sec * 1000000 + start.tv_usec) / 1000;
    endTimeMs = (1.0 * end.tv_sec * 1000000 + end.tv_usec) / 1000;
    costTime_map.insert(std::pair<double, double>(startTimeMs, endTimeMs));

    int rst = WriteResult(input0_files[i], outputs,FLAGS_mode);//这里的outputs大小为 1 * 14336 * 400, 但应当是1 * 14336 * 500
    if (rst != 0) {
        std::cout << "write result failed." << std::endl;
        return rst;
    }
  }

  double average = 0.0;
  int infer_cnt = 0;
  char tmpCh[256] = {0};
  for (auto iter = costTime_map.begin(); iter != costTime_map.end(); iter++) {
      double diff = 0.0;
      diff = iter->second - iter->first;
      average += diff;
      infer_cnt++;
  }

  average = average/infer_cnt;

  snprintf(tmpCh, sizeof(tmpCh), "NN inference cost average time: %4.3f ms of infer_count %d\n", average, infer_cnt);
  std::cout << "NN inference cost average time: "<< average << "ms of infer_count " << infer_cnt << std::endl;
  std::string file_name = "./time_Result" + std::string("/test_perform_static.txt");
  std::ofstream file_stream(file_name.c_str(), std::ios::trunc);
  file_stream << tmpCh;
  file_stream.close();
  costTime_map.clear();

  return 0;
}
