/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "custom_op_def.h"
#include "ops/ops_func_impl/custom.h"
namespace mindspore::ops {
CustomFuncImpl gCustomFuncImpl;
OpDef gCustom = {
  /*.name_=*/"Custom",
  /*.args_=*/
  {

    {/*.arg_name_=*/"tensors", /*.arg_dtype_=*/DT_TUPLE_TENSOR, /*.as_init_arg_=*/0, /*.arg_handler_=*/"",
     /*.cast_dtype_ =*/{DT_LIST_TENSOR}, /*.is_optional_=*/false},
  },
  /* .returns_ = */
  {
    {/*.arg_name_=*/"out", /*.arg_dtype_=*/DT_TUPLE_TENSOR,
     /*.inplace_input_index_=*/-1},
  },
  /*.signatures_ =*/
  {

  },
  /*.indexes_ =*/
  {
    {"tensors", 0},
  },
  /*.func_impl_=*/gCustomFuncImpl,
  /*.enable_dispatch_ =*/true,
  /*.is_view_ =*/false,
};
}  // namespace mindspore::ops