#include "executor.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/infer_manager.h"
#include "src/litert/cxx_api/converters.h"

namespace mindspore {
int Executor::Build(const std::shared_ptr<ops::BaseOperator> &op, const std::vector<MSTensor> &inputs,
                   const std::shared_ptr<Context> &ms_context) {
  context_ = ContextUtils::Convert(ms_context.get());
  if (context_ == nullptr) {
    MS_LOG(ERROR) << "failed to convert Context to LiteContext.";
    return kLiteError;
    }
   int ret = context_->Init();
   std::string name = op->name();
   auto parame_gen = lite::PopulateRegistry::GetInstance()->GetParameterPtrCreator(name);
  if (parame_gen == nullptr) {
    MS_LOG(ERROR) << "parameter generator is nullptr.";
    return kLiteNullptr;
  }
  parameter_ = parame_gen(op);
  if (parameter_ == nullptr) {
    MS_LOG(ERROR) << "PopulateParameter return nullptr, name: "
                  << name;
    return kLiteNullptr;
  }
  
  auto prim_type = parameter_->type_;
  kernel::KernelKey desc{kernel::KERNEL_ARCH::kCPU, kNumberTypeFloat32, NHWC, prim_type};
  ret = lite::KernelRegistry::GetInstance()->GetKernelExec(inputs_, outputs_, context_.get(),
                                                                      ms_context.get(), desc, parameter_.get(), &kernel_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Get kernem exec failed";
    return ret;
  }
  for (const auto &tensor : inputs) {
    if (tensor.impl() == nullptr) {
      MS_LOG(ERROR) << "Tensor " << tensor.Name() << " is nullptr.";
      return kLiteNullptr;
    }
    auto lite_impl = std::static_pointer_cast<LiteTensorImpl>(tensor.impl());
    auto lite_tensor = static_cast<lite::Tensor *>(lite_impl->lite_tensor());
    inputs_.emplace_back(lite_tensor);
  }
  for (int i = 0; i < 1; ++i) {
    lite::Tensor *output_tensor = new (std::nothrow) lite::Tensor();
    if (output_tensor == nullptr) {
      MS_LOG(ERROR) << "Failed to allocate tensor.";
      return kLiteNullptr;
    }
    output_tensor->set_category(lite::Category::VAR);
    outputs_.emplace_back(output_tensor);
  }
  
  ret = KernelInferShape(inputs_, outputs_, parameter_.get());
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Kernel infer shape failed";
    return ret;
  }
  ret = kernel_->Prepare();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Kernel prepare failed";
    return ret;
  }
  return RET_OK;
}

int Executor::Run(const std::vector<MSTensor> &inputs, std::vector<MSTensor> *outputs) {
    for (size_t i = 0; i < inputs.size(); ++i) {
    auto user_input = inputs[i];
    if (user_input.impl() == nullptr) {
      MS_LOG(ERROR) << "Tensor " << user_input.Name() << " is nullptr.";
      return kLiteError;
    }
    auto lite_impl = std::static_pointer_cast<LiteTensorImpl>(user_input.impl());
    inputs_[i] = static_cast<lite::Tensor *>(lite_impl->lite_tensor());
    inputs_[i]->set_category(lite::Category::GRAPH_INPUT);
  }
  kernel_->set_in_tensors(inputs_);
  int ret = kernel_->Execute();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "execute error.";
    return ret;
  }
  outputs->clear();
  for (size_t i = 0; i < outputs_.size(); i++) {
    auto impl = std::make_shared<LiteTensorImpl>(outputs_[i]);
    if (impl == nullptr || impl->lite_tensor() == nullptr) {
      MS_LOG(ERROR) << "Create tensor failed.";
      return RET_ERROR;
    }
    auto tensor = MSTensor(impl);
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Create tensor failed.";
      return RET_ERROR;
    }
    outputs->emplace_back(tensor);
  }
  return RET_OK;
}
}