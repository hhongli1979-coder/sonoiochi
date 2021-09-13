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

#include "memory_helper.h"

namespace mindspore {
namespace opt {
MemoryHelper::~MemoryHelper() {
//  auto iter_stu = student_sparsify_nodes_.begin();
//  while (iter_stu != student_sparsify_nodes_.end()) {
//    if (iter_stu->second.weights != nullptr && iter_stu->second.outputs != nullptr) {
////      delete (iter_stu->second.weights);
////      iter_stu->second.weights = nullptr;
//      delete (iter_stu->second.outputs);
//      iter_stu->second.outputs = nullptr;
//      delete [] inputs_data_[iter_stu->first];
//      inputs_data_[iter_stu->first] = nullptr;
//    }
//  }
//  auto iter_tea = teacher_sparsify_nodes_.begin();
//  while (iter_tea != teacher_sparsify_nodes_.end()) {
//    if (iter_tea->second.weights != nullptr && iter_tea->second.outputs != nullptr) {
////      delete (iter_tea->second.weights);
////      iter_tea->second.weights = nullptr;
//      delete (iter_tea->second.outputs);
//      iter_tea->second.outputs = nullptr;
//    }
//  }
}
}
}