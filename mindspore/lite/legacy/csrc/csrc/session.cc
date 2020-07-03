/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "csrc/graph.h"
#include "csrc/graph_execution.h"
#include "cinclude/session.h"
#include "csrc/inner_context.h"
#include "cinclude/errorcode.h"
#include "common_c/mslog.h"
#include "csrc/runtime/runtime_api.h"
#ifdef SUPPORT_NPU
#include "csrc/npu_graph_execution.h"
#include "csrc/operator/npu/npu_model_manager.h"
#endif

namespace mindspore {
namespace predict_c {
Context m_ctx;
bool m_isConfig = false;

// In 32bits, this evaluates to 2GB - 1
static constexpr auto MAX_BUFFER_SIZE = ((1ULL << (sizeof(int32_t) * 8 - 1)) - 1);

Unique_ptr<Session> CreateSession(const char *graphBuf, size_t size, const Context &ctx) {
  if (graphBuf == nullptr) {
    MS_LOGE("the graphBuf is nullptr");
    return nullptr;
  }
  if (size <= 0 || size > MAX_BUFFER_SIZE) {
    MS_LOGE("the size is invalid");
    return nullptr;
  }
  Unique_ptr<Session> session(new Session(ctx));
  auto ret = session->Init(graphBuf, size);
  if (ret != RET_OK) {
    MS_LOGE("Init session failed.");
    return nullptr;
  }
  return session;
}

void ConfigEnv(const Context &ctx) {
  if (m_isConfig) {
    return;
  }
  m_isConfig = true;
  m_ctx.cpuBindMode = ctx.cpuBindMode;
  m_ctx.threadNum = ctx.threadNum;

  ConfigThreadPool(ctx.cpuBindMode, ctx.threadNum);
}

void Session::BindThread(bool ifBind) {
  if (_ctx->cpuBindMode != NO_BIND) {
    DoAllThreadBind(ifBind, static_cast<int>(_ctx->cpuBindMode));
  }
}

Session::Session(const Context &ctx) {

  Context cfgCtx;
  if (!m_isConfig) {
    cfgCtx.cpuBindMode = NO_BIND;
    cfgCtx.threadNum = 4;
    ConfigEnv(cfgCtx);
  }
  cfgCtx = ctx;
  if (cfgCtx.threadNum > m_ctx.threadNum) {
    cfgCtx.threadNum = m_ctx.threadNum;
  }
  _ctx = new InnerContext(ctx);
  _ctx->cpuBindMode = ctx.cpuBindMode;
}

int Session::Init(const char *graphBuf, size_t size) {
#ifdef USE_HIAI_DDK
  if (_ctx->deviceCtx.type == DT_NPU) {
    if (!CheckNPUDevice()) {
      MS_LOGI("the device does not support npu op");
      _ctx->deviceCtx.type = DT_CPU;
    }
  }
#else
  _ctx->deviceCtx.type = DT_CPU;
#endif

  if (_ctx == nullptr) {
    MS_LOGE("inner context is null");
    return RET_NULL_PTR;
  }
  _graph = Graph::CreateFromBuf(graphBuf, size, reinterpret_cast<InnerContext *>(_ctx));

  if (_graph == nullptr) {
    MS_LOGE("Graph create from buf failed.");
    return RET_NULL_PTR;
  }

  _executor = new GraphExecution(_graph, reinterpret_cast<InnerContext *>(_ctx));
  return RET_OK;
}

Session::~Session() {
  if (_executor != nullptr) {
    delete _executor;
  }
  if (_graph != nullptr) {
    delete _graph;
  }
  if (_ctx != nullptr) {
    delete _ctx;
  }
}

int Session::Resize(const Vector<Tensor *> &inputs) {
  if (_graph == nullptr || inputs.size() == 0 || _ctx == nullptr) {
    MS_LOGE("inputs is null");
    return RET_ERROR;
  }
  if (_ctx->deviceCtx.type == DT_NPU) {
    MS_LOGE("the npu device does not support resize input shape");
    return RET_ERROR;
  }

  auto ret = _graph->Resize(inputs);
  return ret;
}

int Session::Run(const Vector<Tensor *> &inputs) {
  auto ret = RET_OK;
  Resize(inputs);
  ret = _executor->Run(inputs);
  return ret;
}

int Session::RunWithCallback(const Vector<Tensor *> &inputs, const TensorCallBack &before,
                             const TensorCallBack &after) {
  auto ret = RET_OK;

  ret = _executor->Run(inputs, before, after);
  return ret;
}

Vector<Tensor *> Session::GetInput(){
  return _graph->GetInputs();
}

Vector<Pair<String, Vector<Tensor *>>>Session::GetAllOutput() {
  return _graph->MoveOutputsMap();
}
}  // namespace predict_c
}  // namespace mindspore
