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

#ifndef MINDSPORE_COL2IM_H
#define MINDSPORE_COL2IM_H

#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/op_utils.h"
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
    namespace ops {
        constexpr auto kNameCol2im = "Col2im";
        class Col2im : public PrimitiveC {
        public:
            Col2im() : PrimitiveC(kNameCol2im) { InitIOName({"x", "output_size"}, {"y"}); }
            explicit Col2im(const std::string k_name) : PrimitiveC(k_name) { InitIOName({"x", "output_size"}, {"y"}); }
            ~Col2im() = default;
            MS_DECLARE_PARENT(Col2im, PrimitiveC);
        };
        AbstractBasePtr Col2imInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args);
        using PrimCol2imPtr = std::shared_ptr<Col2im>;
    }  // namespace ops
}  // namespace mindspore

#endif //MINDSPORE_COL2IM_H
