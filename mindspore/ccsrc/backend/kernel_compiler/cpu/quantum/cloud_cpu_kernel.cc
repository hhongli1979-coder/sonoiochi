#include "backend/kernel_compiler/cpu/quantum/cloud_cpu_kernel.h"
#include "utils/ms_utils.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
void CloudCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  this->ip_ = AnfAlgo::GetNodeAttr<string>(kernel_node, "ip");
  this->port_ = AnfAlgo::GetNodeAttr<string>(kernel_node, "port");
  // check for ip and port

  // connect to the cloud service
  this->client_ = socket(AF_INET, SOCK_STREAM, 0);
  struct sockaddr_in ser_addr;
  memset(&ser_addr, 0, sizeof(ser_addr));
  ser_addr.sin_family = AF_INET;
  ser_addr.sin_addr.s_addr = inet_addr((char *)this->ip_.c_str());
  ser_addr.sin_port = htons(atoi((this->port_).c_str()));
  int re = connect(this->client_, (struct sockaddr *)&ser_addr, sizeof(struct sockaddr));
  if (re < 0) {
    MS_LOG(EXCEPTION) << "connect to the server failed, please check your internet.";
  }
}
bool CloudCPUKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                            const std::vector<AddressPtr> &outputs) {
  return true;
}
}  // namespace kernel
}  // namespace mindspore