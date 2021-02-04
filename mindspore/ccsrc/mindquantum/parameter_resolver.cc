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

#include "mindquantum/parameter_resolver.h"

namespace mindspore {
namespace mindquantum {
ParameterResolver::ParameterResolver()
    : data(ParaType()), no_grad_parameters(ParaSetType()), requires_grad_parameters(ParaSetType()) {}

ParameterResolver::ParameterResolver(const ParaType &data_, const ParaSetType &no_grad_parameters_,
                                     const ParaSetType &requires_grad_parameters_)
    : data(data_), no_grad_parameters(no_grad_parameters_), requires_grad_parameters(requires_grad_parameters_) {}
}  // namespace mindquantum
}  // namespace mindspore
