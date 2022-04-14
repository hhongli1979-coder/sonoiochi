#include <string>
#include <memory>

namespace mindspore {
class CNode {};
using CNodePtr = std::shared_ptr<CNode>;
namespace device {
namespace cpu {

void SetKernelInfo(const CNodePtr &kernel_node) {}

bool IsDynamicParamKernel(const std::string &op_name) { return false; }

}  // namespace cpu
}  // namespace device
}  // namespace mindspore
