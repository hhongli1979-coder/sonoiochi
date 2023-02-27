#include <memory>
#include "src/common/ops/operator_populate/operator_populate_register.h"
#include "src/litert/kernel_exec.h"
#include "nnacl/op_base.h"
#include "lite/include/errorcode.h"
#include "litert/inner_context.h"

namespace mindspore {
using namespace lite;
class Executor {
 public:
  Executor() = default;
  ~Executor() = default;

  int Build(const std::shared_ptr<ops::BaseOperator> &op, const std::vector<MSTensor> &inputs,
            const std::shared_ptr<Context> &ms_context);
  int Run(const std::vector<MSTensor> &inputs, std::vector<MSTensor> *outputs);

 private:
  std::shared_ptr<lite::InnerContext> context_ = nullptr;
  OpParameter *parameter_;
  kernel::KernelExec *kernel_ = nullptr;
  std::vector<lite::Tensor *> inputs_;
  std::vector<lite::Tensor *> outputs_;
};
}  // namespace mindspore