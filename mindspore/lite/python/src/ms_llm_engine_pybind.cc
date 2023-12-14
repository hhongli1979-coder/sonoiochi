/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "include/api/types.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "mindspore/lite/src/extendrt/cxx_api/llm_engine/ms_llm_engine.h"
#include "mindspore/lite/src/extendrt/cxx_api/llm_engine/ms_llm_config.h"
#include "src/common/log_adapter.h"
#include "mindspore/lite/python/src/common_pybind.h"

namespace mindspore::lite {
namespace py = pybind11;
std::vector<MSTensorPtr> PyMSLLMEnginePrefill(llm::MSLLMEngine *ms_llm_engine,
                                              const std::vector<MSTensorPtr> &inputs_ptr) {
  if (ms_llm_engine == nullptr) {
    MS_LOG(ERROR) << "Model object cannot be nullptr";
    return {};
  }
  std::vector<MSTensor> inputs = MSTensorPtrToMSTensor(inputs_ptr);
  auto output = ms_llm_engine->Prefill(inputs);
  return MSTensorToMSTensorPtr(output);
}

std::vector<MSTensorPtr> PyMSLLMEngineDecoder(llm::MSLLMEngine *ms_llm_engine,
                                              const std::vector<MSTensorPtr> &inputs_ptr) {
  if (ms_llm_engine == nullptr) {
    MS_LOG(ERROR) << "Model object cannot be nullptr";
    return {};
  }
  std::vector<MSTensor> inputs = MSTensorPtrToMSTensor(inputs_ptr);
  auto output = ms_llm_engine->Decode(inputs);
  return MSTensorToMSTensorPtr(output);
}

void MSLLMEnginePyBind(const py::module &m) {
  py::class_<mindspore::llm::LLMModelConfig>(m, "LLMModelConfig_")
    .def(py::init<>())
    .def_readwrite("prefill_model_paths", &mindspore::llm::LLMModelConfig::prefill_model_paths)
    .def_readwrite("prefill_context", &mindspore::llm::LLMModelConfig::prefill_context)
    .def_readwrite("prefill_config_file", &mindspore::llm::LLMModelConfig::prefill_config_file)
    .def_readwrite("prefill_model_options", &mindspore::llm::LLMModelConfig::prefill_model_options)
    .def_readwrite("decoder_model_paths", &mindspore::llm::LLMModelConfig::decoder_model_paths)
    .def_readwrite("decoder_context", &mindspore::llm::LLMModelConfig::decoder_context)
    .def_readwrite("decoder_config_file", &mindspore::llm::LLMModelConfig::decoder_config_file)
    .def_readwrite("decoder_model_options", &mindspore::llm::LLMModelConfig::decoder_model_options)
    .def_readwrite("tokenizer_path", &mindspore::llm::LLMModelConfig::tokenizer_path);

  py::class_<mindspore::llm::KVCacheConfig>(m, "KVCacheConfig_")
    .def(py::init<>())
    .def_readwrite("max_size", &mindspore::llm::KVCacheConfig::max_size)
    .def_readwrite("block_size", &mindspore::llm::KVCacheConfig::block_size)
    .def_readwrite("swap_space", &mindspore::llm::KVCacheConfig::swap_space);

  (void)py::class_<mindspore::llm::MSLLMEngine, std::shared_ptr<mindspore::llm::MSLLMEngine>>(m, "MSLLMEngine_")
    .def(py::init<>())
    .def("init_", &mindspore::llm::MSLLMEngine::Init, py::call_guard<py::gil_scoped_release>())
    .def("prefill_", &PyMSLLMEnginePrefill, py::call_guard<py::gil_scoped_release>())
    .def("decoder_", &PyMSLLMEngineDecoder, py::call_guard<py::gil_scoped_release>());
}
}  // namespace mindspore::lite
