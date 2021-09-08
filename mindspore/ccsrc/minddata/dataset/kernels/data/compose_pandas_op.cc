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
#include "minddata/dataset/kernels/data/compose_pandas_op.h"

#include <vector>

#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/kernels/py_func_op.h"
#include "minddata/dataset/kernels/ir/data/transforms_ir.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {

Status ComposePandasOp::OutputShape(const std::vector<TensorShape> &inputs, std::vector<TensorShape> &outputs) {
  std::vector<TensorShape> in_shapes = inputs;
  for (auto &op : ops_) {
    RETURN_IF_NOT_OK(op->OutputShape(in_shapes, outputs));
    in_shapes = std::move(outputs);  // outputs become empty after move
  }
  outputs = std::move(in_shapes);
  return Status::OK();
}
Status ComposePandasOp::OutputType(const std::vector<DataType> &inputs, std::vector<DataType> &outputs) {
  std::vector<DataType> in_types = inputs;
  for (auto &op : ops_) {
    RETURN_IF_NOT_OK(op->OutputType(in_types, outputs));
    in_types = std::move(outputs);  // outputs become empty after move
  }
  outputs = std::move(in_types);
  return Status::OK();
}
Status ComposePandasOp::Compute(const TensorRow &inputs, TensorRow *outputs) {
  //Can switch on type of panddas factory here... if python fn do things differently
  if (!init_ops_){
    //if Factory if python factory
    std::unique_lock<std::mutex> lock(mutex_);
    if (!init_ops_){
      std::vector<std::shared_ptr<TensorOp>> tensor_ops;
      py::list pyfunc_ops;
      for (auto &op_ir : ops_ir_) {
	std::shared_ptr<transforms::PandasOperation> op = std::static_pointer_cast<transforms::PandasOperation>(op_ir);
        //transforms::PandasOperation pandas_op = reinterpret_cast<transforms::PandasOperation>(op);
        py::function func = op->BuildPython();
        //py::function func = reinterpret_cast<std::shared_ptr<transforms::PandasOperation>>(op_ir)->BuildPython();
	pyfunc_ops.append(func);
      }

      py::gil_scoped_acquire gil_acquire;
      py::object py_trans = py::module::import("mindspore.dataset.transforms.py_transforms");
      py::object comp_fn = py_trans.attr("Compose");
      ops_.push_back(std::make_shared<PyFuncOp>( comp_fn(pyfunc_ops)));
    //(void)std::transform(ops_ir_.begin(), ops_ir_.end(), std::back_inserter(tensor_ops),
    //                            [](std::shared_ptr<TensorOperation> op) -> std::shared_ptr<TensorOp> { return op->BuildPython(); });
    
    
    //TODO: else if factory is ME
      init_ops_ = true;
    }
  }
  IO_CHECK_VECTOR(inputs, outputs);
  TensorRow in_rows = inputs;
  for (auto &op : ops_) {
    RETURN_IF_NOT_OK(op->Compute(in_rows, outputs));
    in_rows = std::move(*outputs);  // after move, *outputs become empty
  }
  (*outputs) = std::move(in_rows);
  return Status::OK();
}

ComposePandasOp::ComposePandasOp(const std::vector<std::shared_ptr<TensorOperation>> &ops) : ops_ir_(ops), init_ops_(false){
  if (ops_ir_.empty()) {
    MS_LOG(ERROR) << "Compose: op_list is empty, this might lead to Segmentation Fault.";
  } else if (ops_ir_.size() == 1) {
    MS_LOG(WARNING) << "Compose: op_list has only 1 op. Compose is probably not needed.";
  }
  //Note the Tensor ops will be built on first call to compute....  This just stores the IR of each operation on init
}

}  // namespace dataset
}  // namespace mindspore
