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

#include "ir/value.h"

namespace mindspore {
using ContextPtr = abstract::AnalysisContextPtr;

abstract::AbstractBasePtr Scalar::ToAbstract() { return nullptr; }

abstract::AbstractBasePtr StringImm::ToAbstract() { return nullptr; }

abstract::AbstractBasePtr RefKey::ToAbstract() { return nullptr; }

abstract::AbstractBasePtr AnyValue::ToAbstract() { return nullptr; }

abstract::AbstractBasePtr ValueTuple::ToAbstract() { return nullptr; }

abstract::AbstractBasePtr ValueList::ToAbstract() { return nullptr; }

abstract::AbstractBasePtr ValueSlice::ToAbstract() { return nullptr; }

abstract::AbstractBasePtr KeywordArg::ToAbstract() { return nullptr; }

abstract::AbstractBasePtr ValueDictionary::ToAbstract() { return nullptr; }
}  // namespace mindspore
