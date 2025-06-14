/**
 *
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

#include "debug/checksum/checksum_kernel.h"
#include "include/backend/mem_reuse/mem_tracker.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_a.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"

namespace mindspore {
namespace checksum {
constexpr auto kCheckSum = "CheckSum";
constexpr auto kOutputAddress = "OutputAddress";
constexpr auto kWorkspaceAddress = "WorkspaceAddress";

KernelTensorPtr CreateOutputKernelTensor(const DeviceContext *device_context, const TypeId &dtype_id,
                                         const ShapeVector &shape) {
  MS_EXCEPTION_IF_NULL(device_context);

  auto shape_ptr = std::make_shared<abstract::Shape>(shape);
  auto type = std::make_shared<TensorType>(TypeIdToType(dtype_id));
  size_t byte_size = std::accumulate(shape.begin(), shape.end(), UnitSizeInBytes(dtype_id), std::multiplies<size_t>());
  auto tensor = AnfAlgo::CreateKernelTensor(shape_ptr, type, nullptr, nullptr, byte_size,
                                            kernel::GetFormatFromEnumToStr(Format::DEFAULT_FORMAT), dtype_id, shape,
                                            device_context->device_context_key().device_name_,
                                            device_context->device_context_key().device_id_);
  tensor->set_stream_id(kDefaultStreamIndex);
  auto device_addr = tensor->device_address();
  MS_EXCEPTION_IF_NULL(device_addr);
  device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddTask, kCheckSum, kOutputAddress, "");
  device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddMemInfo, kCheckSum, device::tracker::MemType::kOther,
                                                 device_addr->GetSize(), device_addr.get());
  if (!device_context->device_res_manager_->AllocateMemory(device_addr.get(), kDefaultStreamIndex)) {
    MS_LOG(EXCEPTION) << "CheckSum allocate outputs memory failed";
  }
  return tensor;
}

KernelTensorPtr CreateWorkspaceKernelTensor(const DeviceContext *device_context, const size_t &workspace_size) {
  MS_EXCEPTION_IF_NULL(device_context);

  auto kernel_tensor = AnfAlgo::CreateKernelTensor(nullptr, workspace_size, Format::DEFAULT_FORMAT, kTypeUnknown,
                                                   ShapeVector(), device_context->device_context_key().device_name_,
                                                   device_context->device_context_key().device_id_);
  kernel_tensor->set_stream_id(kDefaultStreamIndex);

  auto device_address = kernel_tensor->device_address();
  MS_EXCEPTION_IF_NULL(device_address);
  device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddTask, kCheckSum, kWorkspaceAddress, "");
  device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddMemInfo, kCheckSum, device::tracker::MemType::kWorkSpace,
                                                 device_address->GetSize(), device_address.get());
  if (!device_context->device_res_manager_->AllocateMemory(device_address.get(), kDefaultStreamIndex)) {
    MS_LOG(EXCEPTION) << "CheckSum allocate dynamic workspace memory failed";
  }
  MS_LOG(DEBUG) << "Create workspace device address:" << device_address;
  return kernel_tensor;
}

class BaseKernel {
  public:
    BaseKernel(const DeviceContext *device_context, const string &kernel_name)
      : device_context_(device_context), kernel_name_(kernel_name) {
      MS_EXCEPTION_IF_NULL(device_context);
      MS_EXCEPTION_IF_NULL(device_context_->device_res_manager_);
      MS_VLOG(VL_ASCEND_SILENT_CHECK) << "Construct kernel, kernel name: " << kernel_name;
      kernel_mod_ = device_context_->GetKernelExecutor(false)->CreateKernelMod(kernel_name);
      MS_EXCEPTION_IF_NULL(kernel_mod_);
    }

    void LaunchKernelAsync(std::vector<KernelTensor *> inputs, std::vector<KernelTensor *> outputs,
                           const uint32_t stream_id) {
      auto workspace = GetWorkSpaceDeviceAddress(inputs, outputs);
      std::vector<KernelTensor *> workspaces;
      if (workspace != nullptr) {
        workspaces.emplace_back(workspace.get());
      }

      stream_id_ = stream_id;
      void *stream_ptr = device_context_->device_res_manager_->GetStream(stream_id_);
      MS_EXCEPTION_IF_NULL(stream_ptr);

      MS_VLOG(VL_ASCEND_SILENT_CHECK) << "Launch kernel, kernel name: " << kernel_name_ << ", stream: " << stream_id_;
      bool ret = kernel_mod_->Launch(inputs, workspaces, outputs, stream_ptr);
      if (!ret) {
        MS_LOG(EXCEPTION) << "Launch Kernel failed, kernel name: " << kernel_name_
                          << ", stream: " << stream_id_;
      }
    }

  protected:
    std::vector<KernelTensorPtr> GetExtraInputsDeviceAddress(int64_t dim_value, bool keepdims_value) {
      std::vector<int64_t> dim_vec = {dim_value};
      auto dim = std::make_shared<KernelTensor>(nullptr, kInt64, MakeValue(dim_vec));
      MS_EXCEPTION_IF_NULL(dim);
      auto keepdims = std::make_shared<KernelTensor>(nullptr, kBool, MakeValue(keepdims_value));
      MS_EXCEPTION_IF_NULL(keepdims);
      return {dim, keepdims};
    }

    KernelTensorPtr GetOutputDeviceAddress(const KernelTensor *input, int64_t dim, bool keepdims,
                                           TypeId dtype=kTypeUnknown) {
      ShapeVector shape = input->GetShapeVector();
      if (dim >= static_cast<int64_t>(shape.size())) {
        MS_LOG(EXCEPTION) << "dim " << dim << " should be less than input dimension "
                          << shape.size();
      }
      if (keepdims) {
        shape[dim] = 1;
      } else {
        shape.erase(shape.begin() + dim);
      }
      if (dtype == kTypeUnknown) {
        dtype = input->dtype_id();
      }
      return CreateOutputKernelTensor(device_context_, dtype, shape);
    }

    virtual KernelTensorPtr GetWorkSpaceDeviceAddress(const std::vector<KernelTensor *> &inputs,
                                                      const std::vector<KernelTensor *> &outputs) {
      auto ret = kernel_mod_->Resize(inputs, outputs);
      if (ret) {
        MS_LOG(EXCEPTION) << "Kernel resize failed, kernel name: " << kernel_name_ << ", errno: " << ret;
      }
      auto workspace = kernel_mod_->GetWorkspaceSizeList();
      if (!workspace.empty() && workspace[0] != 0) {
        MS_VLOG(VL_ASCEND_SILENT_CHECK) << "Kernel name: " << kernel_name_
                                        << ", input shape: " << inputs[0]->GetShapeVector()
                                        << ", input dtype: " << TypeIdToString(inputs[0]->dtype_id())
                                        << ", output shape: " << outputs[0]->GetShapeVector()
                                        << ", output dtype: " << TypeIdToString(outputs[0]->dtype_id())
                                        << ", workspace size: " << workspace[0];
        return CreateWorkspaceKernelTensor(device_context_, workspace[0]);
      }
      return nullptr;
    }

    const DeviceContext *device_context_{nullptr};
    string kernel_name_;
    kernel::KernelModPtr kernel_mod_;
    uint32_t stream_id_ = kDefaultStreamIndex;
};

class SumKernel : public BaseKernel {
  public:
    explicit SumKernel(const DeviceContext *device_context)
        : BaseKernel(device_context, ops::kNameSumExt) {}

    KernelTensorPtr LaunchKernelAsync(KernelTensor *input, int64_t dim, bool keepdims, const uint32_t stream_id) {
      MS_EXCEPTION_IF_NULL(input);
      std::vector<KernelTensor *> inputs{input};
      auto extra_inputs = GetExtraInputsDeviceAddress(dim, keepdims);
      std::transform(extra_inputs.begin(), extra_inputs.end(), std::back_inserter(inputs),
                     [](const auto &extra_input) { return extra_input.get(); });

      auto output = GetOutputDeviceAddress(input, dim, keepdims, kNumberTypeFloat32);
      MS_EXCEPTION_IF_NULL(output);
      std::vector<KernelTensor *> outputs{output.get()};

      BaseKernel::LaunchKernelAsync(inputs, outputs, stream_id);
      return output;
    }

  protected:
};

class AbsKernel : public BaseKernel {
  public:
    explicit AbsKernel(const DeviceContext *device_context)
        : BaseKernel(device_context, ops::kNameAbs) {}

    KernelTensorPtr LaunchKernelAsync(KernelTensor *input, const uint32_t stream_id) {
      MS_EXCEPTION_IF_NULL(input);
      std::vector<KernelTensor *> inputs{input};

      auto output = CreateOutputKernelTensor(device_context_, input->dtype_id(), input->GetShapeVector());
      MS_EXCEPTION_IF_NULL(output);
      std::vector<KernelTensor *> outputs{output.get()};

      BaseKernel::LaunchKernelAsync(inputs, outputs, stream_id);
      return output;
    }
};

class MatMulKernel : public BaseKernel {
  public:
    MatMulKernel(const DeviceContext *device_context, const string &kernel_name = ops::kNameMatMul)
        : BaseKernel(device_context, kernel_name) {}

    // inputs: {input_a, input_b, transpose_a, transpose_b}, dtype_a == dtype_b, dim=2
    KernelTensorPtr LaunchKernelAsync(std::vector<KernelTensor *> &inputs, const uint32_t stream_id) {
      auto output = GetOutputDeviceAddress(inputs);
      MS_EXCEPTION_IF_NULL(output);
      std::vector<KernelTensor *> outputs{output.get()};

      BaseKernel::LaunchKernelAsync(inputs, outputs, stream_id);
      return output;
    }

  protected:
    KernelTensorPtr GetOutputDeviceAddress(const std::vector<KernelTensor *> &inputs) {
      KernelTensor* input_a = inputs[0];
      MS_EXCEPTION_IF_NULL(input_a);
      ShapeVector shape_a = input_a->GetShapeVector();
      KernelTensor* input_b = inputs[1];
      MS_EXCEPTION_IF_NULL(input_b);
      ShapeVector shape_b = input_b->GetShapeVector();
      bool trans_a = inputs[2]->GetValueWithCheck<bool>();
      bool trans_b = inputs[3]->GetValueWithCheck<bool>();
      ShapeVector shape(2);
      shape[0] = trans_a? shape_a[1] : shape_a[0];
      shape[1] = trans_b? shape_b[0] : shape_b[1];
      return CreateOutputKernelTensor(device_context_, input_a->dtype_id(), shape);
    }

    KernelTensorPtr GetWorkSpaceDeviceAddress(const std::vector<KernelTensor *> &inputs,
                                              const std::vector<KernelTensor *> &outputs) override {
      auto ret = kernel_mod_->Resize(inputs, outputs);
      if (ret) {
        MS_LOG(EXCEPTION) << "Kernel resize failed, kernel name: " << kernel_name_ << ", errno: " << ret;
      }
      auto workspace = kernel_mod_->GetWorkspaceSizeList();
      if (!workspace.empty() && workspace[0] != 0) {
        MS_VLOG(VL_ASCEND_SILENT_CHECK) << "Kernel name: " << kernel_name_
                                        << ", input_a shape: " << inputs[0]->GetShapeVector()
                                        << ", input_b shape: " << inputs[1]->GetShapeVector()
                                        << ", output shape: " << outputs[0]->GetShapeVector()
                                        << ", dtype: " << TypeIdToString(inputs[0]->dtype_id())
                                        << ", workspace size: " << workspace[0];
        return CreateWorkspaceKernelTensor(device_context_, workspace[0]);
      }
      return nullptr;
    }
};

// tensor * scalar
class MulsKernel : public BaseKernel {
  public:
    explicit MulsKernel(const DeviceContext *device_context)
        : BaseKernel(device_context, ops::kNameMuls) {}

    KernelTensorPtr LaunchKernelAsync(KernelTensor *input, float scalar, const uint32_t stream_id) {
      MS_EXCEPTION_IF_NULL(input);
      auto scalar_tensor = std::make_shared<KernelTensor>(nullptr, input->GetType(), MakeValue(scalar));
      std::vector<KernelTensor *> inputs{input, scalar_tensor.get()};

      auto output = CreateOutputKernelTensor(device_context_, input->dtype_id(), input->GetShapeVector());
      MS_EXCEPTION_IF_NULL(output);
      std::vector<KernelTensor *> outputs{output.get()};

      BaseKernel::LaunchKernelAsync(inputs, outputs, stream_id);
      return output;
    }
};

class MaxDimKernel : public BaseKernel {
  public:
    explicit MaxDimKernel(const DeviceContext *device_context)
        : BaseKernel(device_context, ops::kNameMaxDim) {}

    KernelTensorPtr LaunchKernelAsync(KernelTensor *input, int64_t dim, bool keepdims, const uint32_t stream_id) {
      MS_EXCEPTION_IF_NULL(input);
      std::vector<KernelTensor *> inputs{input};
      auto extra_inputs = GetExtraInputsDeviceAddress(dim, keepdims);
      std::transform(extra_inputs.begin(), extra_inputs.end(), std::back_inserter(inputs),
                     [](const auto &extra_input) { return extra_input.get(); });

      std::vector<KernelTensorPtr> output = GetOutputDeviceAddress(input, dim, keepdims);
      MS_EXCEPTION_IF_CHECK_FAIL(output.size() == 2, "output size is not equal 2");;
      std::vector<KernelTensor *> outputs{output[0].get(), output[1].get()};

      BaseKernel::LaunchKernelAsync(inputs, outputs, stream_id);
      return output[0];
    }

  protected:
    std::vector<KernelTensorPtr> GetOutputDeviceAddress(const KernelTensor *input, int64_t dim, bool keepdims) {
      auto indices = BaseKernel::GetOutputDeviceAddress(input, dim, keepdims, kNumberTypeInt64);
      auto output = BaseKernel::GetOutputDeviceAddress(input, dim, keepdims);
      std::vector<KernelTensorPtr> outputs{output, indices};
      return outputs;
    }
};

class CastKernel : public BaseKernel {
  public:
    explicit CastKernel(const DeviceContext *device_context)
        : BaseKernel(device_context, ops::kNameCast) {}

    KernelTensorPtr LaunchKernelAsync(KernelTensor *input, TypeId dtype_id, const uint32_t stream_id) {
      MS_EXCEPTION_IF_NULL(input);
      std::vector<KernelTensor *> inputs{input};

      auto output = CreateOutputKernelTensor(device_context_, dtype_id, input->GetShapeVector());
      MS_EXCEPTION_IF_NULL(output);
      std::vector<KernelTensor *> outputs{output.get()};

      BaseKernel::LaunchKernelAsync(inputs, outputs, stream_id);
      return output;
    }
};

class AddKernel : public BaseKernel {
  public:
    explicit AddKernel(const DeviceContext *device_context)
        : BaseKernel(device_context, ops::kNameAdd) {}

    KernelTensorPtr LaunchKernelAsync(KernelTensor *input, KernelTensor *other ,const uint32_t stream_id) {
      MS_EXCEPTION_IF_NULL(input);
      std::vector<KernelTensor *> inputs{input, other};

      auto output = CreateOutputKernelTensor(device_context_, input->dtype_id(), input->GetShapeVector());
      MS_EXCEPTION_IF_NULL(output);
      std::vector<KernelTensor *> outputs = {output.get()};

      BaseKernel::LaunchKernelAsync(inputs, outputs, stream_id);
      return output;
    }
};

class SubKernel : public BaseKernel {
   public:
    explicit SubKernel(const DeviceContext *device_context)
        : BaseKernel(device_context, ops::kNameSub) {}

    KernelTensorPtr LaunchKernelAsync(KernelTensor *input, KernelTensor *other ,const uint32_t stream_id) {
      MS_EXCEPTION_IF_NULL(input);
      std::vector<KernelTensor *> inputs{input, other};

      auto output = CreateOutputKernelTensor(device_context_, input->dtype_id(), input->GetShapeVector());
      MS_EXCEPTION_IF_NULL(output);
      std::vector<KernelTensor *> outputs = {output.get()};

      BaseKernel::LaunchKernelAsync(inputs, outputs, stream_id);
      return output;
    }
};

class MaxKernel : public BaseKernel{
  public:
    explicit MaxKernel(const DeviceContext *device_context) : BaseKernel(device_context, ops::kNameMax) {}
    virtual KernelTensorPtr LaunchKernelAsync(KernelTensor *input, const uint32_t stream_id) {
      MS_EXCEPTION_IF_NULL(input);
      std::vector<KernelTensor *> inputs{input};
      auto output = CreateOutputKernelTensor(device_context_, input->dtype_id(), input->GetShapeVector());
      MS_EXCEPTION_IF_NULL(output);
      std::vector<KernelTensor *> outputs = {output.get()};

      auto workspace = GetWorkSpaceDeviceAddress(inputs, outputs);
      std::vector<KernelTensor *> workspaces;
      if (workspace != nullptr) {
        workspaces.emplace_back(workspace.get());
      }

      stream_id_ = stream_id;
      void *stream_ptr = device_context_->device_res_manager_->GetStream(stream_id_);
      MS_EXCEPTION_IF_NULL(stream_ptr);

      MS_VLOG(VL_ASCEND_SILENT_CHECK) << "Launch kernel, kernel name: " << kernel_name_ << ", stream: " << stream_id_;
      bool ret = kernel_mod_->Launch(inputs, workspaces, outputs, stream_ptr);
      if (!ret) {
        MS_LOG(EXCEPTION) << "Launch Kernel failed, kernel name: " << kernel_name_ << ", stream: " << stream_id_;
      }
      return output;
    }
};

// TODO: union of all internal kernels
const std::set<TypeId> CheckSumKernel::supported_dtype_ = {kNumberTypeBFloat16};

const float CheckSumKernel::factor_ = 1.0 / 256; // 2 ** (-8)

bool CheckSumKernel::IsCheckSumSupported(const std::vector<KernelTensor *> &matmul_inputs,
                                         const std::vector<KernelTensor *> &matmul_outputs) {
  // inputs: a, b, transpose_a, transpose_b
  if (matmul_inputs.size() < 4 || matmul_outputs.size() < 1) {
    MS_LOG(EXCEPTION) << "MatMul input size " << matmul_inputs.size()
                      << "and output size " << matmul_outputs.size() << " is invalid.";
  }
  const std::vector<KernelTensor *> matrices = {matmul_inputs[0], matmul_inputs[1], matmul_outputs[0]};
  for (const auto &matrix : matrices) {
    MS_EXCEPTION_IF_NULL(matrix);
    int dim = matrix->GetShapeVector().size();
    if (dim != 2) {
      MS_VLOG(VL_ASCEND_SILENT_CHECK) << "CheckSum doesn support " << dim << "D input tensors";
      return false;
    }
    TypeId type_id = matrix->dtype_id();
    if (supported_dtype_.find(type_id) == supported_dtype_.end()) {
      MS_VLOG(VL_ASCEND_SILENT_CHECK) << "CheckSum does not support dtype " << TypeIdToType(type_id);
      return false;
    }
  }
  return true;
};

/*
# sum, cast, matmul, max, mul, abs, add, sub
def checksum_bound_high_precision(a, b, c): # a: (M, N), b: (N, K), c: (M, K)
    t = 23
    c_sum = torch.sum(c, dim=-1, dtype=torch.float32) # c_sum: (M, )
    b1 = torch.sum(b, dim=-1, keepdim=True, dtype=torch.float32) # b1: (N, 1)
    c1 = torch.matmul(a.to(torch.float32), b1) # c1: (M, 1)
    c1_trans = c1.squeeze(-1) # c1_trans: (M, ), change KernelTensor Shape

    n_b = b.shape[-1]
    m_b = b.shape[0]
    n = c.shape[-1]

    c_max, _ = torch.max(torch.abs(c), dim=-1) # c_max: (M, )
    c_sum_accum_error = math.sqrt(n * (n + 1) * (2 * n + 1) / 48) * c_max * 2 ** (-t) # c_sum_accum_error: (M, )
    c_ele_round_error_accum = c_max * 2 ** (-8) * math.sqrt(n_b) # c_ele_round_error_accum: (M, )

    b_max, _ = torch.max(torch.abs(b), dim=-1, keepdim=True) # b_max: (N, 1)
    delta_1 = math.sqrt(n_b * (n_b + 1) * (2 * n_b + 1) / 48) * b_max * 2 ** (-t) # delta_1: (N, 1)
    delta_4 = torch.matmul(torch.abs(a), delta_1).squeeze() # delta_4: (M, )
    a_max, _ = torch.max(torch.abs(a), dim=-1) # a_max: (M, )
    delta_2_3  = math.sqrt((m_b * (m_b + 1) * (m_b  + 0.5) + 2 * m_b) / 24) * a_max * torch.max(b_max) * 2 ** (-t) # delta_2_3: (M, )
    error_total = (c_sum_accum_error + c_ele_round_error_accum + delta_2_3 + delta_4).to(torch.float) # error_total: (M, )

    error = torch.abs(c_sum - c1_trans) # error: (M, )
    flag = (error - error_total) > 1e-20 # flag: (M, )
    return torch.any(flag), error // return max(flag), compare with 1e-20 in callback
*/
KernelTensorPtr CheckSumKernel::LaunchKernelAsync(std::vector<KernelTensor *> matmul_inputs,
                                                  std::vector<KernelTensor *> matmul_outputs,
                                                  const std::uint32_t stream_id) {
  KernelTensor* a = matmul_inputs[0];
  MS_EXCEPTION_IF_NULL(a);
  KernelTensor* b = matmul_inputs[1];
  MS_EXCEPTION_IF_NULL(b);
  bool trans_a = matmul_inputs[2]->GetValueWithCheck<bool>();
  bool trans_b = matmul_inputs[3]->GetValueWithCheck<bool>();
  KernelTensor* c = matmul_outputs[0];
  MS_EXCEPTION_IF_NULL(c);

  // a shape(M, N), b shape(N, K), c shape(M, K)
  MS_VLOG(VL_ASCEND_SILENT_CHECK) << "Start launch CheckSum kernels, stream id: " << stream_id;
  // 1. c_sum = torch.sum(c, dim=-1, dtype=torch.float32), shape(M, )
  auto sum_kernel = SumKernel(device_context_);
  int dim = c->GetShapeVector().size() - 1;
  KernelTensorPtr c_sum = sum_kernel.LaunchKernelAsync(c, dim, false, stream_id);
  // 2. b1 = torch.sum(b, dim=-1, keepdim=True, dtype=torch.float32), shape(N, 1)
  dim = trans_b ? 0 : b->GetShapeVector().size() - 1;
  KernelTensorPtr b1 = sum_kernel.LaunchKernelAsync(b, dim, true, stream_id);
  // 3. c1 = torch.matmul(a.to(torch.float32), b1), shape(M, 1)
  auto cast_kernel = CastKernel(device_context_);
  KernelTensorPtr a_cast = cast_kernel.LaunchKernelAsync(a, kNumberTypeFloat32, stream_id);
  auto matmul_kernel = MatMulKernel(device_context_);
  std::vector<KernelTensor *> input_kernel_tensors = {a_cast.get(), b1.get(), matmul_inputs[2], matmul_inputs[3]};
  KernelTensorPtr c1 = matmul_kernel.LaunchKernelAsync(input_kernel_tensors, stream_id);
  // 4. c1 = c1.squeeze(), shape(M, )
  ShapeVector c1_shape = c1->GetShapeVector();
  if (c1_shape.size() != 2 && c1_shape[1] != 1) {
    MS_LOG(EXCEPTION) << "c1 shape " << c1_shape << " cannot be squeezed.";
  }
  ShapeVector squeeze_c1_shape = {c1_shape[0]};
  c1->SetShapeVector(squeeze_c1_shape);
  // // 5. c_std = std(c, dim=-1), shape(M, )
  // auto std_kernel = StdKernel(device_context_);
  // KernelTensorPtr c_std = std_kernel.LaunchKernelAsync(c, 1, false, stream_id);
  // // 6. c_sum_around = abs(c_sum * 2 ** (-8)), shape(M, )
  // auto mul_kernel = MulKernel(device_context_);
  // auto factor_tensor = std::make_shared<tensor::Tensor>(factor_, kFloat32);
  // auto factor_kernel_tensor = std::make_shared<KernelTensor>(nullptr, kFloat32, MakeValue(factor_tensor));
  // input_kernel_tensors = {c_sum.get(), factor_kernel_tensor.get()};
  // c_sum_around_tmp = mul_kernel.LaunchKernelAsync(input_kernel_tensors, stream_id);
  //TODO abs

  return c1;
}
}  // namespace checksum
}  // namespace mindspore