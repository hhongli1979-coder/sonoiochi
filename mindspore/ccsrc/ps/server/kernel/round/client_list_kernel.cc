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

#include "client_list_kernel.h"
#include <build/mindspore/schema/cipher_generated.h>

namespace mindspore {
namespace ps {
bool ClientListKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace, const std::vector<AddressPtr> &outputs) {
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();
  bool response;
  size_t iter_num = kernel_context().curr_iter_num();
  auto U3_client_num =  kernel_context().value<size_t>("U3_client_num");
  size_t total_duration = kernel_context().value<size_t>(kCtxTotalTimeoutDuration);
  MS_LOG(INFO) << "Iteration number is " << iter_num << ", total duration is " << total_duration;

  //:  need add  clients list to kernel context
  if(! kernel_context().has_value("clients_list")) {
    std::vector<std::string> clients_list;
    for (size_t i = 0; i < U3_client_num; i++) {
      std::string fl_id = "f" + std::to_string(i);
      clients_list.push_back(fl_id);
    }
    kernel_context().put_value("clients_list", clients_list);
  }
  auto clients = kernel_context().value<std::vector<std::string>>("clients_list");

  void *req_data = inputs[0]->addr;
  const GetClientList *get_clientlist_req = flatbuffers::GetRoot<GetClientList>(req_data);
  std::string fl_id_src = get_clientlist_req->fl_id()->str();

  if (std::find(clients.begin(), clients.end(), fl_id_src) == clients.end()) {
    MS_LOG(ERROR) << "client not in user list. " <<inputs.size();
    std::string reason = "client " + fl_id_src + " not in user list.";
    BuildClientListRsp(fbb, ResponseCode_SystemError, reason, clients, std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    response =  false;  
  }
  
/*
  while (!kernel_context().has_value(kCtxUpdateModelClientNum)) {
    sleep(100);
  }
  auto clients_num = kernel_context().value<int>(kCtxUpdateModelClientNum);
  auto clients =  kernel_context().value<std::vector<std::string>>(kCtxUpdateModelClientList);
  while (clients.size() != clients_num) {
    sleep(100);
  }
  for (size_t i = 0; i<clients.size();i++) {
    std::cout<<"client : "<<clients[i]<<std::endl;
  }
*/
  if(inputs.size()!=1) {
    MS_LOG(ERROR) << "ClientListKernel needs 1 input,but got " <<inputs.size();
    BuildClientListRsp(fbb, ResponseCode_SystemError, "ClientListKernel input num not match", clients, std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    response =  false;
  }else if(outputs.size()!=1) {
    MS_LOG(ERROR) << "ClientListKernel needs 1 output,but got " <<outputs.size();
    BuildClientListRsp(fbb, ResponseCode_SystemError, "ClientListKernel output num not match", clients, std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    response =  false;
  }else{
    void *req_data = inputs[0]->addr;
    const GetClientList *get_clients_req = flatbuffers::GetRoot<GetClientList>(req_data);
    response = GetClientListRsp(iter_num, U3_client_num, std::to_string(CURRENT_TIME_MILLI.count()), clients, outputs, get_clients_req, fbb);
  }
  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return response;
}

bool ClientListKernel::Reset() {
  MS_LOG(INFO) << "Get Client list kernel reset!";
  return true;
}

void ClientListKernel::BuildClientListRsp(std::shared_ptr<FBBuilder> client_list_resp_builder, const ResponseCode retcode,
                                          const string &reason, std::vector<std::string> clients, const string &next_req_time, const int iteration) {
  auto rsp_reason = client_list_resp_builder->CreateString(reason);
  auto rsp_next_req_time = client_list_resp_builder->CreateString(next_req_time);
  if(clients.size()>0){
    std::vector<flatbuffers::Offset<flatbuffers::String>> clients_vector;
    for(auto client:clients){
      auto client_fb = client_list_resp_builder->CreateString(client);
      clients_vector.push_back(client_fb);
    }
    auto clients_fb = client_list_resp_builder->CreateVector(clients_vector);
    ReturnClientListBuilder rsp_builder(*(client_list_resp_builder.get()));
    rsp_builder.add_retcode(retcode);
    rsp_builder.add_reason(rsp_reason);
    rsp_builder.add_clients(clients_fb);
    rsp_builder.add_iteration(iteration);
    rsp_builder.add_next_req_time(rsp_next_req_time);
    auto rsp_exchange_keys = rsp_builder.Finish();
    client_list_resp_builder->Finish(rsp_exchange_keys);
  }else{
    ReturnClientListBuilder rsp_builder(*(client_list_resp_builder.get()));
    rsp_builder.add_retcode(retcode);
    rsp_builder.add_reason(rsp_reason);
    rsp_builder.add_iteration(iteration);
    rsp_builder.add_next_req_time(rsp_next_req_time);
    auto rsp_exchange_keys = rsp_builder.Finish();
    client_list_resp_builder->Finish(rsp_exchange_keys);
  }
  return;
}
bool ClientListKernel::GetClientListRsp(const size_t cur_iterator, const size_t U3_client_num, std::string next_req_time, std::vector<std::string> clients, const std::vector<AddressPtr> &outputs, const GetClientList *get_clients_req, std::shared_ptr<FBBuilder> fbb) {
  if(! kernel_context().has_value("clients_list")){
    MS_LOG(ERROR) << "FL server clients_list is not exist in context " <<outputs.size();
    BuildClientListRsp(fbb, ResponseCode_SystemError, "FL server clients_list is not exist in context", clients, std::to_string(CURRENT_TIME_MILLI.count()), cur_iterator);
    return false;
  }
  if (get_clients_req == nullptr || fbb == nullptr) {
    MS_LOG(ERROR) << "GetClientList is nullptr or ClientListRsp builder is nullptr.";
    BuildClientListRsp(fbb, ResponseCode_RequestError, "GetClientList is nullptr or ClientListRsp builder is nullptr.", clients, std::to_string(CURRENT_TIME_MILLI.count()), cur_iterator);
    return false;
  }
  if((size_t)get_clients_req->iteration() != cur_iterator){
    MS_LOG(ERROR) << "GetClientList iteration is not valid.";
    BuildClientListRsp(fbb, ResponseCode_OutOfTime, "GetClientList iteration is not valid.", clients, std::to_string(CURRENT_TIME_MILLI.count()), cur_iterator);
    return false;
  }
  if (clients.size() < U3_client_num) {
    MS_LOG(INFO) << "The server is not ready.";
    BuildClientListRsp(fbb, ResponseCode_SucNotReady, "The server is not ready.", clients, std::to_string(CURRENT_TIME_MILLI.count()), cur_iterator);
    return false;
  }
  MS_LOG(INFO) << "send clients_list succeed!";
  BuildClientListRsp(fbb, ResponseCode_SUCCEED, "send clients_list succeed!", clients, std::to_string(CURRENT_TIME_MILLI.count()), cur_iterator);
  return true;
}

REG_ROUND_KERNEL(getClientList, ClientListKernel)

} //namespace ps
} //namespace mindspore
