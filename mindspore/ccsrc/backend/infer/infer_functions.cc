/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "backend/infer/infer_functions.h"
#include <algorithm>
#include <functional>
#include <iterator>
#include <numeric>
#include "abstract/abstract_value.h"
#include "abstract/ops/infer_functions.h"
#include "abstract/param_validator.h"
#include "abstract/utils.h"
#include "ops/op_utils.h"
#include "ops/op_name.h"
#include "utils/anf_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/shape_utils.h"
#include "ops/exp.h"
#include "ops/log.h"
#include "ops/reciprocal.h"
#include "ops/real_div.h"
#include "ops/add.h"
#include "ops/arg_min.h"
#include "ops/equal.h"
#include "ops/greater_equal.h"
#include "ops/greater.h"
#include "ops/not_equal.h"
#include "ops/neg.h"
#include "ops/mul.h"
#include "ops/mod.h"
#include "ops/sub.h"
#include "ops/strided_slice.h"
#include "ops/strided_slice_v2.h"
#include "ops/grad/strided_slice_v2_grad.h"
#include "ops/tile.h"
#include "ops/slice.h"
#include "ops/grad/slice_grad.h"
#include "ops/lstm.h"
#include "ops/stack.h"
#include "ops/rpc_recv.h"
#include "ops/rpc_send.h"
#include "ops/tensor_scatter_arithmetic.h"
#include "ops/max_pool.h"
#include "ops/grad/max_pool_grad.h"
#include "ops/dropout.h"
#include "ops/extract_image_patches.h"
#include "ops/grad/max_pool_grad_with_argmax.h"
#include "ops/max_pool_with_argmax.h"
#include "ops/mirror_pad.h"
#include "ops/opaquePredicate.h"
#include "ops/square.h"
#include "backend/infer/primitive_infer_map.h"

namespace mindspore {
namespace abstract {
REGISTER_PRIMITIVE_BACKEND_EVAL_IMPL(TransposeNOD, prim::kPrimTransposeNOD, abstract::InferImplTranspose, nullptr)
}  // namespace abstract
}  // namespace mindspore
