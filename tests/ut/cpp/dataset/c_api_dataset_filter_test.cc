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
#include "common/common.h"
#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/include/datasets.h"
#include <pybind11/embed.h>
namespace py = pybind11;

using namespace mindspore::dataset::api;
using mindspore::dataset::ShuffleMode;
using mindspore::dataset::Tensor;
using mindspore::dataset::GlobalContext;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

bool func_cpp(uint32_t i){
  return i > i-1;
}

PYBIND11_EMBEDDED_MODULE(example, m) {
m.def("func_cpp", &func_cpp, py::call_guard<py::gil_scoped_release>());
}

TEST_F(MindDataTestPipeline, TestFilterSuccess) {
  // Create a Mnist Dataset
  std::string py_code_dir = datasets_root_path_ + "/testFilter/";
  std::string folder_path = datasets_root_path_ + "/testMnistData/";
  std::shared_ptr<Dataset> ds = Mnist(folder_path, RandomSampler(false, 10));
  ds->InitInitPyInterpreter();
  EXPECT_NE(ds, nullptr);

  //// Create a Filter operation on ds
  std::vector<std::string> in_col = {"label"};
  // auto module = py::module::import("example");
  // auto pyFunc = module.attr("func_cpp").cast<py::function>();
  // ds = ds->Filter(pyFunc, in_col);

  {
    py::gil_scoped_acquire gil_acquire;
    py::print("python embedding running in main thread!");
    py::exec("import sys; sys.path.append(\'" + py_code_dir + "\')");
    py::module calc = py::module::import("calc");
    py::object result = calc.attr("add")(1, 1);
    int n = result.cast<int>();
    std::cout << n << std::endl;
    ds = ds->Filter(calc.attr("num").cast<py::function>(), in_col);
    EXPECT_TRUE(ds != nullptr);
  }

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_TRUE(iter != nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, std::shared_ptr<Tensor>> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;

  while (row.size() != 0) {
    i++;
    auto image = row["col1"];
    MS_LOG(INFO) << "Tensor image shape: " << image->shape();
    iter->GetNextRow(&row);
  }

  EXPECT_EQ(i, 10);

  // Manually terminate the pipeline
  iter->Stop();

}
