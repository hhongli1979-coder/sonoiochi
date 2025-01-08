//
// Created by jojo on 25-1-8.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_OP_FUNCTION_MANUAL_SIN_CC_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_OP_FUNCTION_MANUAL_SIN_CC_H_

#include "pipeline/pynative/pynative_utils.h"
#include "pybind11/pybind11.h"

namespace py = pybind11;
namespace mindspore::pynative {
py::object ME_EXPORT Pyboost_Manual_Sin_Base(const PrimitivePtr &prim, const py::list &args);
}// namespace mindspore::pynative
#endif //MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_OP_FUNCTION_MANUAL_SIN_CC_H_
