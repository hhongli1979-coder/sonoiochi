/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_FRONTEND_OPERATOR_INFER_GENERATOR_H_
#define MINDSPORE_CCSRC_FRONTEND_OPERATOR_INFER_GENERATOR_H_

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <map>
#include "ir/dtype/type.h"
#include "ir/dtype.h"
#include "utils/log_adapter.h"
#include "ms_extension/common/tensor.h"
namespace mindspore {
namespace ops {

static const std::map<TypeId, std::string> custom_infer_type_map = {{kObjectTypeTensorType, "ms::Tensor"},
                                                                    {kNumberTypeInt64, "int64_t"},
                                                                    {kNumberTypeInt32, "int32_t"},
                                                                    {kNumberTypeFloat32, "float"},
                                                                    {kNumberTypeFloat64, "double"}};
using MSTensorPtr = std::shared_ptr<ms::Tensor>;
class AutoInferUtils {
 public:
  AutoInferUtils() = default;
  ~AutoInferUtils() = default;
  std::vector<ms::Tensor> AutoInfer(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);

 private:
  std::vector<TypeId> GetInputsTypeId(const std::vector<AbstractBasePtr> &input_args) const;
  std::string GenerateHeaderCode();
  std::string GetCPPType(TypeId type_id);
  std::string GenerateInferCode(const std::string &op_name, const std::vector<TypeId> &type_ids);
  std::string BuildInferCode(const std::string &source_file);
  std::vector<ms::Tensor> CallInferCode(const std::string &filename, const ::std::string op_name,
                                        std::vector<void *> inputs);
  std::vector<void *> PrepareInputForAutoInfer(const std::vector<AbstractBasePtr> &input_args);
  std::string GetTargetPath(const std::string &source_file);
  std::vector<std::string> GetIncludeOption();
  std::vector<std::string> GetLibraryOption();
  MSTensorPtr GenerateMsTensor(const AbstractBasePtr &input_arg);
  void ClearData(size_t input_size);

  std::string ms_path_;
  std::vector<MSTensorPtr> data_tensor_;
  std::vector<int64_t> data_int64_;
  std::vector<int32_t> data_int32_;
  std::vector<char> data_bool_;
  std::vector<float> data_float_;
  std::vector<double> data_double_;
  std::vector<uint32_t> data_uint32_;
  std::vector<uint64_t> data_uint64_;
};

}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPERATOR_INFER_GENERATOR_H_