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

#ifndef TRC_UTILS_TUNINGUTILS_H_
#define TRC_UTILS_TUNINGUTILS_H_

#include <map>
#include <vector>
#include <string>
#include <utility>

namespace mindspore {
namespace lite {
class TrainModel;
}
namespace session {
class TrainSession;
}
}

mindspore::lite::TrainModel *CreateTuningModel(int feature_dim, int num_classes, int batch_size);
mindspore::lite::TrainModel *TuningModelAddClasses(const char *original_model, int num_of_classes);

int LoadTuningTrainData(mindspore::session::TrainSession* session,
             const std::vector<std::pair<float*, std::string>> &training_data,
             std::map<std::string, unsigned int>* label2id);

int LoadTuningTestData(mindspore::session::TrainSession* session,
             const std::vector<float*> &testing_data);

std::vector<std::string> GetTuningApproximatedLabels(mindspore::session::TrainSession* session,
                                                     std::map<std::string,
                                                     unsigned int>* label2id);

float GetTuningLoss(mindspore::session::TrainSession* session);
#endif  // TRC_UTILS_TUNINGUTILS_H_
