/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_EXCEPTION_H_
#define MINDSPORE_MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_EXCEPTION_H_

#include "utils/py_exception.h"

#define HANDLE_MS_EXCEPTION try {
#define HANDLE_MS_EXCEPTION_END                                    \
  }                                                                \
  catch (py::error_already_set & e) {                              \
    e.restore();                                                   \
    return NULL;                                                   \
  }                                                                \
  catch (const MsPyException &e) {                                 \
    if (e.exception_type() == ExceptionType::IndexError) {         \
      PyErr_SetString(PyExc_IndexError, e.error_info().c_str());   \
    } else if (e.exception_type() == ExceptionType::ValueError) {  \
      PyErr_SetString(PyExc_ValueError, e.error_info().c_str());   \
    } else if (e.exception_type() == ExceptionType::TypeError) {   \
      PyErr_SetString(PyExc_TypeError, e.error_info().c_str());    \
    } else {                                                       \
      PyErr_SetString(PyExc_RuntimeError, e.error_info().c_str()); \
    }                                                              \
    return NULL;                                                   \
  }                                                                \
  catch (...) {                                                    \
    PyErr_SetString(PyExc_RuntimeError, "Unknown Error!");         \
  }                                                                \
  return NULL;

#define HANDLE_MS_EXCEPTION_RET_FAIL_END                           \
  }                                                                \
  catch (py::error_already_set & e) {                              \
    e.restore();                                                   \
    return -1;                                                     \
  }                                                                \
  catch (const MsPyException &e) {                                 \
    if (e.exception_type() == ExceptionType::IndexError) {         \
      PyErr_SetString(PyExc_IndexError, e.error_info().c_str());   \
    } else if (e.exception_type() == ExceptionType::ValueError) {  \
      PyErr_SetString(PyExc_ValueError, e.error_info().c_str());   \
    } else if (e.exception_type() == ExceptionType::TypeError) {   \
      PyErr_SetString(PyExc_TypeError, e.error_info().c_str());    \
    } else {                                                       \
      PyErr_SetString(PyExc_RuntimeError, e.error_info().c_str()); \
    }                                                              \
    return -1;                                                     \
  }                                                                \
  catch (...) {                                                    \
    PyErr_SetString(PyExc_RuntimeError, "Unknown Error!");         \
  }                                                                \
  return -1;

#endif  // MINDSPORE_MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_EXCEPTION_H_
