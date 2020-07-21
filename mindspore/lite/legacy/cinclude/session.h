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

#ifndef PREDICT_INCLUDE_SESSION_C_H_
#define PREDICT_INCLUDE_SESSION_C_H_

#include "cinclude/context.h"
#include "cinclude/tensor.h"
#include "cinclude/ms_collection.h"

namespace mindspore {
namespace predict_c {

///\brief Graph defined by MindSpore predict
///
///\note List public class and interface for reference.
class Graph;

///\brief GraphExecution defined by MindSpore predict
///
///\note List public class and interface for reference.
class GraphExecution;

///\brief Parameters for the callback function, which is for testing and optimizing of model and operator.
///
/// Used to post operator's param to the callback function.
///
///\param[in] nodeType The type of operator
///\param[in] nodeName The name of operator
///\param[in] depends Count of the input tensors for the operator
///\param[in] opExecResult Execution result of the operator, just for after callback function
struct CallBackParam {
  String nodeType;
  String nodeName;
  Vector<String> depends;
  int opExecResult;
};

///\brief Callback function defined by MindSpore predict, which is for testing and optimizing of model and operator.
///
/// It is used to insert callback function, when running neural network executor.
/// The callback function will be called before or after every operator.
///
///\param[in] input The input tensor
///\param[in] output The output tensor
///\param[in] opInfo Parameters of the operator
typedef bool (*TensorCallBack)(Vector<Tensor *> *input, Vector<Tensor *> *output, const CallBackParam &opInfo);

///\brief Session defined by MindSpore predict
class MSPREDICT_API Session {
 public:
  ///\brief Constructor of MindSpore predict session
  ///
  ///\param[in] ctx The context of the session.
  ///
  ///\return Instance of MindSpore predict session.
  explicit Session(const Context &ctx);

  ///\brief Destructor of MindSpore predict session
  ~Session();

  ///\brief init the session
  ///
  ///\param[in] size The size of the session.
  ///\param[in] graphBuf The buffer of the graph, used for build session.
  ///
  /// \return the result of init
  int Init(const char *graphBuf, size_t size);

  ///\brief resize tensor shape size
  ///
  ///\param[in] inputs The input of the session.
  ///
  ///\return the result of this function.
  int Resize(const Vector<Tensor *> &inputs);

  ///\brief Run the session
  ///
  ///\param[in] inputs The input of the session.
  ///
  ///\return the result of this function.
  int Run(const Vector<Tensor *> &inputs);

  ///\brief Run the session with callback
  ///
  ///\param[in] inputs The input of the session.
  ///\param[in] before Pointer of the before callback function
  ///\param[in] afterconst Pointer of the after callback function
  ///
  ///\return the result of this function.
  int RunWithCallback(const Vector<Tensor *> &inputs, const TensorCallBack &before,
                      const TensorCallBack &afterconst);

  ///\brief get the input of session
  ///
  ///\return input node's input tensors if found, empty Vector otherwise.
  Vector<Tensor *> GetInput();

  ///\brief get the output of session
  ///
  ///\param[in] nodeName Given output node name.
  ///
  ///\return output node's output tensors if found, empty Vector otherwise.
  Vector<Tensor *> GetOutput(const String& nodeName);

  ///\brief get the all output of session
  ///
  ///\return every output node's output tensors.
  Vector<Pair<String, Vector<Tensor *>>> GetAllOutput();

  ///\brief bind all threads to specified cpu according to Context set by ConfigEnv
  ///
  /// Bind All thread in thread pool to specified cpu or unbind master thread.
  /// The cpu to be bind is specified by Context set in ConfigEnv API.
  /// This API should be called after ConfigEnv API is called.
  ///
  ///\param[in] ifBind Set true to bind threads or set false to unbind master thread.
  ///
  ///\return void.
  void BindThread(bool ifBind);

 protected:

  Context *_ctx = nullptr;
  Graph *_graph = nullptr;
  GraphExecution *_executor = nullptr;
};

///\brief  MindSpore predict config env
///
/// This function used to config env, and create thread pool.
///
///\param[in] ctx MindSpore predict Context, see introduction of class Context for more information.
///
///\return void.
void MSPREDICT_API ConfigEnv(const Context &ctx);

///\brief MindSpore predict neural network session create function
///
/// This function used to create MindSpore predict neural network session, which will be used to run the neural network.
///
///\param[in] graphBuf The buffer of the graph, used for build session.
///\param[in] size The size of the session.
///\param[in] ctx The context of the session.
///
///\return Instance of MindSpore predict session.
Unique_ptr<Session> MSPREDICT_API CreateSession(const char *graphBuf, size_t size, const Context &ctx);
}  // namespace predict
}  // namespace mindspore

#endif  // PREDICT_INCLUDE_SESSION_H_
