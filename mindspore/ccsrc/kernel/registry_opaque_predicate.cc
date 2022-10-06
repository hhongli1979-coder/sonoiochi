//
// Created by jinxiulang on 25/08/2022.
//

#include "registry_opaque_predicate.h"
#include "utils/info.h"


namespace mindspore{
namespace kernel{
CustomizedOpaquePredicate &CustomizedOpaquePredicate::GetInstance() {
  static CustomizedOpaquePredicate instance;
  return instance;
}

void CustomizedOpaquePredicate::set_func_names() {
  // get the function of get_func_names()
  py::gil_scoped_acquire gil_acquire;
  static const std::string &module_name = "mindspore.ops.operations._opaque_predicate_registry";
  static const std::string &entrance = "get_func_names";
  py::module module = py::module::import(module_name.c_str());
  py::object get_pyfunc_obj = module.attr(entrance.c_str());
  if (get_pyfunc_obj.is_none()) {
    MS_LOG(EXCEPTION) << "Cannot find a python function named " << entrance << "in module" << module_name;
  }
  py::function get_pyfunc = get_pyfunc_obj.cast<py::function>();
  py::tuple func_name_list = get_pyfunc();
  // clear old functions
  func_names_.clear();
  for (size_t i = 0; i < func_name_list.size(); i++) {
    func_names_.push_back(py::str(func_name_list[i]));
  }
  MS_LOG(DEBUG) << "Set function names finished, the number of functions is: " << func_names_.size();

}

const std::vector<std::string> CustomizedOpaquePredicate::get_func_names() {
  return func_names_;
}

py::function CustomizedOpaquePredicate::get_function() {
  py::gil_scoped_acquire gil_acquire;
  // get the function of get_opaque_predicate()
  static const std::string &module_name = "mindspore.ops.operations._opaque_predicate_registry";
  static const std::string &entrance = "get_opaque_predicate";
  py::module module = py::module::import(module_name.c_str());
  py::object get_pyfunc_obj = module.attr(entrance.c_str());
  if (get_pyfunc_obj.is_none()) {
    MS_LOG(EXCEPTION) << "Cannot find a python function named " << entrance << "in module" << module_name;
  }
  py::function get_pyfunc = get_pyfunc_obj.cast<py::function>();

  MS_LOG(WARNING) << "debug func number: " << func_names_.size();
  std::string func_name = func_names_[0];
  MS_LOG(WARNING) << "debug get func name: " << func_name;

  py::object py_func_obj = get_pyfunc(py::str(func_name));
  if (py_func_obj.is_none()) {
    MS_LOG(EXCEPTION) << "Cannot find python func with name: " << func_name;
  }
  return py_func_obj.cast<py::function>();
}

bool CustomizedOpaquePredicate::run_function(float x, float y) {
  if (Py_IsInitialized() != true) {
    MS_LOG(ERROR) << "Py_IsInitialized failed.";
    return false;
  }
  MS_LOG(WARNING) << "debug get input x and y: " << x << ", " << y;
  py::object customized_func = get_function();
  py::gil_scoped_acquire gil_acquire;
  int inputs_num = 2;
  py::tuple inputs(inputs_num);
  inputs[0] = py::float_(x);
  inputs[1] = py::float_(y);
  py::object result = customized_func(*inputs);
  MS_LOG(WARNING) << "debug result: " << py::cast<bool>(result);
  return py::cast<bool>(result);
}

}
}