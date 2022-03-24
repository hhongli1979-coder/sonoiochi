/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include <grpc/grpc.h>
#include <grpcpp/server.h>
#include <grpcpp/impl/codegen/server_context_impl.h>
#include <grpcpp/impl/codegen/server_context.h>
#include <grpcpp/impl/codegen/sync_stream.h>
#include "debug/debugger/grpc_client.h"
#include "test/core/util/port.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <proto/debug_grpc.grpc.pb.h>

using debugger::Chunk;
using debugger::EventListener;
using debugger::EventReply;
using debugger::EventReply_Status_FAILED;
using debugger::GraphProto;
using debugger::Heartbeat;
using debugger::Metadata;
using debugger::TensorProto;
using debugger::WatchpointHit;

using ::testing::_;
using ::testing::AtLeast;
using ::testing::DoAll;
using ::testing::Return;
using ::testing::SaveArg;
using ::testing::SetArgPointee;
using ::testing::WithArg;

class MockEventListenerStub : public EventListener::StubInterface {
 public:
  MOCK_METHOD3(WaitCMD,
               ::grpc::Status(::grpc::ClientContext *context, const ::debugger::Metadata &request,
                              ::debugger::EventReply *response),
               (override));
  MOCK_METHOD3(SendHeartbeat,
               ::grpc::Status(::grpc::ClientContext *context, const ::debugger::Heartbeat &request,
                              ::debugger::EventReply *response),
               (override));
  MOCK_METHOD3(SendMetadata,
               ::grpc::Status(::grpc::ClientContext *context, const ::debugger::Metadata &request,
                              ::debugger::EventReply *response),
               (override));
  MOCK_METHOD2(SendGraph, ::grpc::Status(::grpc::ClientContext *context, ::debugger::EventReply *response), (override));
  MOCK_METHOD2(SendTensors, ::grpc::Status(::grpc::ClientContext *context, ::debugger::EventReply *response),
               (override));
  MOCK_METHOD2(SendWatchpointHits, ::grpc::Status(::grpc::ClientContext *context, ::debugger::EventReply *response),
               (override));
  MOCK_METHOD2(SendMultiGraphs, ::grpc::Status(::grpc::ClientContext *context, ::debugger::EventReply *response),
               (override));
};

class MockClientWriter : public ::grpc::ClientWriterInterface<W> {
 public:
  MockClientWriter() = default;
  MOCK_METHOD1(Finish, grpc::Status());
  MOCK_METHOD2(Write, bool(const W &, const WriteOptions));
  MOCK_METHOD(WritesDone, bool());
};

class MockGrpc : public ::testing::Test {
 protected:
  void SetUp() {
    kernel_graph = nullptr;
    debugger = Debugger::GetInstance();
    auto ms_context = MsContext::GetInstance();
    debugger->Init(device_id_, ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET));
    std::string host = "localhost";
    std::string port = "50051";
    client = std::make_unique<GrpcClient>(host, port);
  }

  void TearDown() {
    debugger = nullptr;
    client = nullptr;
    kernel_graph = nullptr;
  }

  std::unique_ptr<GrpcClient> client;
  std::shared_ptr<Debugger> debugger;
  std::shared_ptr<KernelGraph> kernel_graph;
};

TEST_F(MockGrpc, WaitCMDTest) {
  debugger_->PreExecute(kernel_graph);
  MockEventListenerStub *stub;
  Metadata metadata;
  EXPECT_CALL(stub, WaitCMD(_, _, _)).Times(AtLeast(1)).WillOnce(Return(grpc::Status::OK));
  client_.SetStub(&stub);
  EventReply reply = client_->WaitForCommand(metadata);

  EXPECT_NE(reply, EventReply_Status_FAILED);
}

TEST_F(MockGrpc, SendHeartbeatTest) {
  MockEventListenerStub *stub;
  Heartbeat heartbeat;
  EXPECT_CALL(stub, WaitCMD(_, _, _)).Times(AtLeast(1)).WillOnce(Return(grpc::Status::OK));
  client_.SetStub(&stub);
  EventReply reply = client_->SendHeartbeat(heartbeat);

  EXPECT_NE(reply, EventReply_Status_FAILED);
}

TEST_F(MockGrpc, SendMetadataTest) {
  MockEventListenerStub *stub;
  Metadata metadata;
  EXPECT_CALL(stub, WaitCMD(_, _, _)).Times(AtLeast(1)).WillOnce(Return(grpc::Status::OK));
  client_.SetStub(&stub);
  EventReply reply = client_->SendMetadata(heartbeat);

  EXPECT_NE(reply, EventReply_Status_FAILED);
}

TEST_F(MockGrpc, SendGraphTest) {
  MockEventListenerStub *stub;
  auto w = new MockClientWriter<Chunk>();

  EXPECT_CALL(*w, Write(_, _)).Times(AtLeast(1)).WillRepeatedly(Return(true));
  EXPECT_CALL(*w, WritesDone());
  EXPECT_CALL(*w, Finish()).WillOnce(Return(Status::OK));
  EXPECT_CALL(stub, SendGraphRaw(_, _)).WillOnce(Return(w)));

  client_.SetStub(&stub);
  GraphProto graph_proto;
  EventReply reply = client_->SendGraph(graph_proto);

  EXPECT_NE(reply, EventReply_Status_FAILED);
}

TEST_F(MockGrpc, SendTensorsTest) {
  MockEventListenerStub *stub;
  auto w = new MockClientWriter<Chunk>();

  EXPECT_CALL(*w, Write(_, _)).Times(AtLeast(1)).WillRepeatedly(Return(true));
  EXPECT_CALL(*w, WritesDone());
  EXPECT_CALL(*w, Finish()).WillOnce(Return(Status::OK));
  EXPECT_CALL(stub, SendGraphRaw(_, _)).WillOnce(Return(w)));

  client_.SetStub(&stub);
  EventReply reply = client_->SendGraph(heartbeat);

  EXPECT_NE(reply, EventReply_Status_FAILED);
}

TEST_F(MockGrpc, SendWatchpointHitsTest) {
  MockEventListenerStub *stub;
  auto w = new MockClientWriter<Chunk>();

  EXPECT_CALL(*w, Write(_, _)).Times(AtLeast(1)).WillRepeatedly(Return(true));
  EXPECT_CALL(*w, WritesDone());
  EXPECT_CALL(*w, Finish()).WillOnce(Return(Status::OK));
  EXPECT_CALL(stub, SendGraphRaw(_, _)).WillOnce(Return(w)));

  client_.SetStub(&stub);
  EventReply reply = client_->SendGraph(heartbeat);

  EXPECT_NE(reply, EventReply_Status_FAILED);
}

TEST_F(MockGrpc, SendMultiGraphsTest) {
  MockEventListenerStub *stub;
  auto w = new MockClientWriter<Chunk>();

  EXPECT_CALL(*w, Write(_, _)).Times(AtLeast(1)).WillRepeatedly(Return(true));
  EXPECT_CALL(*w, WritesDone());
  EXPECT_CALL(*w, Finish()).WillOnce(Return(Status::OK));
  EXPECT_CALL(stub, SendGraphRaw(_, _)).WillOnce(Return(w)));

  client_.SetStub(&stub);
  EventReply reply = client_->SendGraph(heartbeat);

  EXPECT_NE(reply, EventReply_Status_FAILED);
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  std::string SelectGrpcTest = common::GetEnv("RUN_GTEST");
  if (!SelectGrpcTest.empty()) {
    ::testing::GTEST_FLAG(filter) = SelectGrpcTest + "*";
  }
  return RUN_ALL_TESTS();
}
