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

#include "ps/elastic_scaling.h"

namespace mindspore {
namespace ps {
ElasticScaling &ElasticScaling::RegisterBarrierBeforeScaleOut(const std::string &module,
                                                              const BarrierBeforeScaleOut &barrier) {
  scale_out_barriers_.try_emplace(module, barrier);
  return *this;
}

ElasticScaling &ElasticScaling::RegisterBarrierBeforeScaleIn(const std::string &module,
                                                             const BarrierBeforeScaleIn &barrier) {
  scale_in_barriers_.try_emplace(module, barrier);
  return *this;
}

ElasticScaling &ElasticScaling::RegisterScaleOutHandler(const std::string &module, const ScaleOutHandler &handler) {
  scale_out_handlers_.try_emplace(module, handler);
  return *this;
}

ElasticScaling &ElasticScaling::RegisterScaleInHandler(const std::string &module, const ScaleInHandler &handler) {
  scale_in_handlers_.try_emplace(module, handler);
  return *this;
}
}  // namespace ps
}  // namespace mindspore
