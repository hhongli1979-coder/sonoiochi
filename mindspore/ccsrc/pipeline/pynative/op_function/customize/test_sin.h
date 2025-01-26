//
// Created by jojo on 25-2-15.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_OP_FUNCTION_CUSTOMIZE_TEST_SIN_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_OP_FUNCTION_CUSTOMIZE_TEST_SIN_H_

#include "pybind11/pybind11.h"

namespace mindspore::pynative {
void RegisterManualFunction(py::module *m);
}  // namespace mindspore::pynative
#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_OP_FUNCTION_CUSTOMIZE_TEST_SIN_H_
