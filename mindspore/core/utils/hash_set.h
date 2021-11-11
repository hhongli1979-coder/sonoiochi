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

#ifndef MINDSPORE_CORE_UTILS_HASH_SET_H_
#define MINDSPORE_CORE_UTILS_HASH_SET_H_

#include <functional>
#include "parallel_hashmap/phmap.h"

namespace mindspore {
template <typename T, typename Hash = std::hash<T>, typename Equal = std::equal_to<T>>
using HashSet = phmap::flat_hash_set<T, Hash, Equal>;
}  // namespace mindspore

#endif  // MINDSPORE_CORE_UTILS_HASH_SET_H_
