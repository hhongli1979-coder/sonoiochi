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
#ifndef EXAMPLES_DATASET_MOCK_MODEL_H_
#define EXAMPLES_DATASET_MOCK_MODEL_H_

#include <unordered_map>
#include <memory>
#include <vector>

#include "tensor.h"
#include "iterator.h"

using namespace mindspore::dataset;

using TensorMap = std::unordered_map<std::string, std::shared_ptr<Tensor>>;

class Model {
  public:
    Model() = default;

    void train(std::shared_ptr<Dataset> dataset);
  private:
    
    void _train_network(TensorMap &input);
};

#endif  // EXAMPLES_DATASET_MOCK_MODEL_H_