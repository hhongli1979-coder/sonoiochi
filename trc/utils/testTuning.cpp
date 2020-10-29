/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include <fstream>
#include <tuple>
#include <filesystem>

#include "include/train_session.h"
#include "include/train_model.h"
#include "include/ms_tensor.h"
#include "include/context.h"
#include "tuningUtils.h"

const char *tuning_model2_name = "TuningModel2.ms";
float cats_image[1000];
float dogs_image[1000];
float rats_image[1000];
float pigs_image[1000];
int main() {
  auto context = new mindspore::lite::Context;
  context->device_type_ = mindspore::lite::DT_CPU;
  context->cpu_bind_mode_ = mindspore::lite::NO_BIND;
  context->thread_num_ = 1;

  std::map<std::string, unsigned int> label2id;
  std::fill(cats_image, cats_image + 1000, 0.2);
  std::fill(dogs_image, dogs_image + 1000, 0.2);
  std::fill(rats_image, dogs_image + 1000, 0.2);
  std::fill(pigs_image, cats_image + 1000, 0.2);
  cats_image[0] = 1;
  dogs_image[1] = 1;
  rats_image[2] = 1;
  pigs_image[3] = 1;
  std::vector<std::pair<float *, std::string>> training_data = {std::pair<float *, std::string>(cats_image, "Cats"),
                                                                std::pair<float *, std::string>(dogs_image, "Dogs")};
  std::vector<float *> testing_data = {cats_image, dogs_image};
  std::vector<std::pair<float *, std::string>> training_extra_data = {
    std::pair<float *, std::string>(rats_image, "Rats"), std::pair<float *, std::string>(pigs_image, "Pigs")};
  std::vector<float *> testing_extra_data = {rats_image, pigs_image};

  {
    auto tuning_model2 = CreateTuningModel(1000, 2, 2);
    auto session = mindspore::session::TrainSession::CreateSession(context);
    assert(nullptr != session);
    auto ret = session->CompileTrainGraph(tuning_model2);
    session->Train();

    // Train Loop
    for (int i = 0; i < 100; i++) {
      LoadTuningTrainData(session, training_data, &label2id);
      session->RunGraph();
      if ((i + 1) % 10 == 0) std::cout << "(" << i + 1 << ") Loss is " << GetTuningLoss(session) << std::endl;
    }

    session->Eval();
    LoadTuningTestData(session, testing_data);
    session->RunGraph();

    auto labels = GetTuningApproximatedLabels(session, &label2id);
    for (auto it = labels.begin(); it != labels.end(); ++it) std::cout << *it << std::endl;

    {
      size_t fb_size;
      auto buf = session->ExportToBuf(nullptr, &fb_size);
      std::string path = tuning_model2_name;
      std::ofstream ofs(path);
      assert(true == ofs.good());
      assert(true == ofs.is_open());

      ofs.seekp(0, std::ios::beg);
      ofs.write((const char *)buf, fb_size);
      ofs.close();
    }
  }

  {
    auto tuning_model4 = TuningModelAddClasses(tuning_model2_name, 4);

    auto new_session = mindspore::session::TrainSession::CreateSession(context);
    assert(nullptr != new_session);
    auto ret = new_session->CompileTrainGraph(tuning_model4);
    new_session->Eval();

    LoadTuningTestData(new_session, testing_data);
    new_session->RunGraph();

    auto labels = GetTuningApproximatedLabels(new_session, &label2id);
    for (auto it = labels.begin(); it != labels.end(); ++it) std::cout << *it << std::endl;

    // Train Loop
    new_session->Train();
    for (int i = 0; i < 300; i++) {
      LoadTuningTrainData(new_session, (i % 2) ? training_data : training_extra_data, &label2id);
      new_session->RunGraph();
      if ((i + 1) % 10 == 0) std::cout << "(" << i + 1 << ") Loss is " << GetTuningLoss(new_session) << std::endl;
    }

    new_session->Eval();

    LoadTuningTestData(new_session, testing_data);
    new_session->RunGraph();
    labels = GetTuningApproximatedLabels(new_session, &label2id);
    for (auto it = labels.begin(); it != labels.end(); ++it) std::cout << *it << std::endl;

    LoadTuningTestData(new_session, testing_extra_data);
    new_session->RunGraph();
    labels = GetTuningApproximatedLabels(new_session, &label2id);
    for (auto it = labels.begin(); it != labels.end(); ++it) std::cout << *it << std::endl;
  }

  printf("return success\n");
  return 0;
}
