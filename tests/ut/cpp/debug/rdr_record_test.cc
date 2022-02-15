#ifdef _WIN32
  #include <io.h>
#elif __linux__
  #include <dirent.h>
#endif
#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include "common/common_test.h"
#include "debug/rdr/string_recorder.h"
#include "debug/rdr/stream_exec_order_recorder.h"
#include "mindspore/core/ir/anf.h"
#include "mindspore/core/abstract/dshape.h"
#include "frontend/operator/ops.h"
#include "pipeline/jit/static_analysis/static_analysis.h"

#undef ENABLE_D
namespace mindspore {
class TestRecord : public UT::Common {
 public:
  TestRecord() {}
};

bool FindFile(std::string path, std::string name)
{
#ifdef _WIN32
  intptr_t hFile = 0;
  struct _finddata_t fileinfo;
  std::string p;
  std::vector<std::string> filenames;
  if ((hFile = _findfirst(p.assign(path).append("\\*").c_str(), &fileinfo)) != -1) {
    do {
      if ((fileinfo.attrib & _A_SUBDIR)) {
        continue;
      } else {
        filenames.push_back(fileinfo.name);
      }
    } while (_findnext(hFile, &fileinfo) == 0);
    _findclose(hFile);
  }
  bool ret = false;
  for (auto filename: filenames) {
    std::cout <<"file: " << filename << std::endl;
    if(filename.find(name) != std::string::npos) {
      ret = true;
      break;
    }
  }
  return ret;
#elif __linux__
  bool ret = false;
  struct dirent *dp;
  DIR *dirp = opendir(path.c_str());
  if (dirp != nullptr) {
    std::vector<std::string> filenames;
    while((dp = readdir(dirp)) != nullptr) {
      // if the file is . or .., skip it
      if(!strcmp(dp->d_name, ".") || !strcmp(dp->d_name, "..")){
        continue; // do nothing for "useless" directories
      }
      // if the file ends with ~, skip it also
      if (dp->d_name[strlen(dp->d_name)-1]=='~') {
        continue;
      }
      filenames.push_back(std::string(dp->d_name));
    }

    for (auto filename: filenames) {
      std::cout <<"file: " << filename << std::endl;
      if(filename.find(name) != std::string::npos) {
        ret = true;
        break;
      }
    }
  }
  closedir(dirp);
  return ret;
#endif
}

// Feature: RDR Recorder
// Description: Make a String recorder
// Expectation: Export string recorder with no exception
TEST_F(TestRecord, test_string_recorder) {
  std::string submodule_name = "TEST";
  std::string name = "string_recorder";
  std::string data = "this is a test for string recorder";
  StringRecorderPtr string_recorder = std::make_shared<StringRecorder>(submodule_name, name, data);
  string_recorder->Export();

  ASSERT_TRUE(FindFile("rank_0/rdr/", "TEST.string_recorder"));
}

using Shape = std::vector<int64_t>;
using Shapes = std::vector<Shape>;
CNodePtr Create_Node(Shape x, Shape y, Shape out) {
  FuncGraphPtr func_graph = std::make_shared<FuncGraph>();
  ParameterPtr param1 = func_graph->add_parameter();
  ParameterPtr param2 = func_graph->add_parameter();
  param1->set_name("x");
  param2->set_name("y");
  BaseShapePtr shape1 = std::make_shared<abstract::Shape>(x);
  BaseShapePtr shape2 = std::make_shared<abstract::Shape>(y);
  BaseShapePtr shape3 = std::make_shared<abstract::Shape>(out);
  AbstractBasePtr abstract1 = abstract::FromValue(static_cast<int64_t>(1), false);
  AbstractBasePtr abstract2 = abstract::FromValue(static_cast<int64_t>(1), false);
  AbstractBasePtr abstract3 = abstract::FromValue(static_cast<int64_t>(1), false);
  abstract1->set_shape(shape1);
  abstract2->set_shape(shape2);
  abstract3->set_shape(shape3);
  param1->set_abstract(abstract1);
  param2->set_abstract(abstract2);
  std::vector<AnfNodePtr> inputs;
  inputs.push_back(NewValueNode(prim::kPrimMatMul));
  inputs.push_back(param1);
  inputs.push_back(param2);
  CNodePtr node = func_graph->NewCNode(inputs);
  PrimitivePtr prim = node->input(0)->cast<ValueNodePtr>()->value()->cast<PrimitivePtr>();
  ValuePtr transpose_a = MakeValue(false);
  ValuePtr transpose_b = MakeValue(false);
  prim->set_attr("transpose_a", transpose_a);
  prim->set_attr("transpose_b", transpose_b);

  node->set_abstract(abstract3);
  return node;
}

kernel::KernelBuildInfoPtr CreateKernelBuildInfo(const std::vector<std::string> &inputs_format,
                                                 const std::vector<std::string> &outputs_format,
                                                 const std::vector<TypeId> &inputs_device_type,
                                                 const std::vector<TypeId> &outputs_device_type,
                                                 KernelType kernel_type) {
  kernel::KernelBuildInfo::KernelBuildInfoBuilder builder1;
  builder1.SetInputsFormat(inputs_format);
  builder1.SetOutputsFormat(outputs_format);
  builder1.SetInputsDeviceType(inputs_device_type);
  builder1.SetOutputsDeviceType(outputs_device_type);
  builder1.SetKernelType(kernel_type);
  return builder1.Build();
}

// Feature: RDR Recorder
// Description: Make a StreamExecOrder recorder
// Expectation: Export StreamExecOrder recorder with no exception
TEST_F(TestRecord, test_stream_exec_order_recorder) {
  std::string submodule_name = "TEST";
  std::string name = "assign_stream";
  std::vector<CNodePtr> exec_orders;

  Shape inputs_x_dims = {64, 32};
  Shape inputs_y_dims = {32, 64};
  Shape outputs_dims = {64, 64};
  CNodePtr node = Create_Node(inputs_x_dims, inputs_y_dims, outputs_dims);
  node->set_kernel_info(std::make_shared<device::KernelInfo>());
  AnfAlgo::SetSelectKernelBuildInfo(
    CreateKernelBuildInfo({kOpFormat_DEFAULT, kOpFormat_DEFAULT}, {kOpFormat_DEFAULT},
                          {kNumberTypeFloat32, kNumberTypeFloat32}, {kNumberTypeFloat32}, TBE_KERNEL),
    node.get());

  exec_orders.emplace_back(node);
  StreamExecOrderRecorderPtr stream_exec_order_recorder =
    std::make_shared<StreamExecOrderRecorder>(submodule_name, name, exec_orders);
  stream_exec_order_recorder->Export();
  ASSERT_TRUE(FindFile("rank_0/rdr/", "TEST.assign_stream"));
}
}  // namespace mindspore

