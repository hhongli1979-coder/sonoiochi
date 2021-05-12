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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CPU_NNACL_REGISTER_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CPU_NNACL_REGISTER_H_

namespace mindspore {
namespace kernel {
class CPUNnaclRegister {
 public:
  static CPUNnaclRegister &GetInstance();

  ~CPUNnaclRegister();

  enum class CpuIsa { kSse = 0, kAvx = 1 };

  int Register();

 private:
  CPUNnaclRegister();

 private:
  void *handle_ = nullptr;
  bool registed_ = false;
  CpuIsa isa_ = CpuIsa::kSse;

 public:
  CPUNnaclRegister(CPUNnaclRegister &) = delete;
  void operator=(const CPUNnaclRegister &) = delete;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CPU_NNACL_REGISTER_H_
