//
// Created by jinxiulang on 25/08/2022.
//

#ifndef MINDSPORE_REGISTRY_OPAQUE_PREDICATE_H
#define MINDSPORE_REGISTRY_OPAQUE_PREDICATE_H

#include <vector>
#include <utility>
#include <string>
#include <memory>
#include <map>
#include <mutex>
#include <unordered_map>
#include <list>

#include "pybind11/pybind11.h"
#include <Python.h>
#include "pybind11/numpy.h"
#include "include/backend/visible.h"

namespace py = pybind11;
namespace mindspore {
namespace kernel{
class BACKEND_EXPORT CustomizedOpaquePredicate{
 public:
  static CustomizedOpaquePredicate &GetInstance();
  void set_func_names();
  const std::vector<std::string> get_func_names();
  bool run_function(float x, float y);
  py::function get_function();

 private:
  CustomizedOpaquePredicate()
          : func_names_({}) {}
  ~CustomizedOpaquePredicate() = default;

  std::vector<std::string> func_names_;
  int calling_count_ = 0;
};
}
}


#endif //MINDSPORE_REGISTRY_OPAQUE_PREDICATE_H
