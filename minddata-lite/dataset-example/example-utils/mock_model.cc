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
#include "mock_model.h"
#include "datasets.h"
#include "dataset/core/config_manager.h"
#include "example-utils/tensor_validators.h"

void Model::train(std::shared_ptr<Dataset> dataset) {
    // Create an iterator over the result of the above dataset
    // This will trigger the creation of the Execution Tree and launch it.
    std::shared_ptr<Iterator> iter = dataset->CreateIterator();

    // Iterate the dataset and get the each row
    uint64_t i = 0;
    for (auto &row: *iter) {
        _train_network(row);
    }

    // Manually terminate the pipeline
    iter->Stop();
}

void Model::_train_network(TensorMap &input) {
    std::cout << "##############new step###############" << std::endl;
    for (auto &ts_map: input) {
        std::cout << "col_name: " << ts_map.first << ", shape: " << ts_map.second->shape() << std::endl;
    }
    int64_t id;
    input["id"]->GetItemAt(&id, std::vector<dsize_t>(0));
    std::cout << "Tensor (id=" << id << ") passed validation" << std::endl;
}