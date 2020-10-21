/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include <fstream>
#include "common/common_test.h"
#include "mindspore/lite/src/runtime/opencl/opencl_runtime.h"
#include "src/runtime/kernel/opencl/cl/arithmetic.cl.inc"

namespace mindspore {

static void TestCase(const std::string program_source) {
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();

  std::string build_options =
      "-DFLT=float -DFLT4=float4 -DFLT16=float16 -DAS_FLT4=as_float4  -DAS_UINT4=as_uint4 -DUINT4=uint4 "
      "-DWRITE_IMAGE=write_imagef -DREAD_IMAGE=read_imagef -DTO_FLT=convert_float  -DTO_FLT4=convert_float4 ";
  auto binary = ocl_runtime->GetBinariesFromSource(program_source, build_options);
  std::ofstream fout("./program_test.inc");
  fout << "#include <vector>" << std::endl;
  fout << "std::vector<std::vector<unsigned char>> program_binary = {" << std::endl;
  for (const auto &item : binary) {
    fout << "  {" << std::endl;
    for (const auto &c : item) {
      fout << "0x" << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c) << ",";
    }
    fout << "}," << std::endl;
  }
  fout << "};" << std::endl;
  fout.close();

  lite::opencl::OpenCLRuntime::DeleteInstance();
}

class TestOpenCLProgram : public mindspore::CommonTest {
 public:
  TestOpenCLProgram() {}
};

TEST_F(TestOpenCLProgram, Program) {
  TestCase(arithmetic_source);
}
}  // namespace mindspore
