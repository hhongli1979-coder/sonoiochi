import grpc
import numpy as np
import ms_service_pb2
import ms_service_pb2_grpc


def run():
    channel = grpc.insecure_channel('localhost:50051')
    stub = ms_service_pb2_grpc.MSServiceStub(channel)
    # request = ms_service_pb2.PredictRequest()
    # request.name = 'haha'
    # response = stub.Eval(request)
    # print("ms client received: " + response.message)

    request = ms_service_pb2.PredictRequest()
    request.data.tensor_shape.dims.extend([32, 1, 32, 32])
    request.data.tensor_type = ms_service_pb2.MS_FLOAT32
    request.data.data = (np.ones([32, 1, 32, 32]).astype(np.float32) * 0.01).tobytes()

    request.label.tensor_shape.dims.extend([32])
    request.label.tensor_type = ms_service_pb2.MS_INT32
    request.label.data = np.ones([32]).astype(np.int32).tobytes()

    result = stub.Predict(request)
    #result_np = np.frombuffer(result.result.data, dtype=np.float32).reshape(result.result.tensor_shape.dims)
    print("ms client received: ")
    #print(result_np)

    # future_list = []
    # times = 1000
    # for i in range(times):
    #     async_future = stub.Eval.future(request)
    #     future_list.append(async_future)
    #     print("async call, future list add item " + str(i));
    #
    # for i in range(len(future_list)):
    #     async_result = future_list[i].result()
    #     print("ms client async get result of item " + str(i))



if __name__ == '__main__':
    run()
