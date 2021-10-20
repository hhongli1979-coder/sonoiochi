file(GLOB_RECURSE _CURRENT_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
set_property(SOURCE ${_CURRENT_SRC_FILES} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_MD)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-rpath,$ORIGIN:$ORIGIN/..:$ORIGIN/../lib")

if(ENABLE_MDQ)
    ms_grpc_generate(MULTI_DEVICE_QUEUE_PROTO_SRCS MULTI_DEVICE_QUEUE_PROTO_HDRS "multi_device_queue_grpc.proto")

    add_library(engine-multi-device-queue-server OBJECT
            ${MULTI_DEVICE_QUEUE_PROTO_SRCS}
            ${MULTI_DEVICE_QUEUE_PROTO_HDRS}
            multi_device_queue_shared_memory.cc
            multi_device_queue_request.cc
            multi_device_queue_grpc_server.cc
            multi_device_queue_server.cc
            multi_device_queue_client_handle.cc)
    add_dependencies(engine-multi-device-queue-server mindspore::protobuf engine-cache-server)

    add_library(engine-multi-device-queue-client OBJECT
            ${MULTI_DEVICE_QUEUE_PROTO_SRCS}
            ${MULTI_DEVICE_QUEUE_PROTO_HDRS}
            multi_device_queue_shared_memory.cc
            multi_device_queue_request.cc
            multi_device_queue_client.cc
            multi_device_queue_grpc_client.cc)
    add_dependencies(engine-multi-device-queue-client mindspore::protobuf engine-cache-server)

    add_executable(mdq_client multi_device_queue_client_main.cc)
    set_target_properties(mdq_client PROPERTIES INSTALL_RPATH ${MINDSPORE_RPATH})

    if(ENABLE_GPU)
        target_link_libraries(mdq_client
                engine-multi-device-queue-client
                _c_dataengine
                _c_mindrecord
                mindspore
                mindspore::protobuf
                mindspore_gvar
                ${CUDNN_LIBRARY_PATH}
                ${PYTHON_LIBRARIES}
                ${SECUREC_LIBRARY}
                pthread
                -Wl,--no-as-needed
                mindspore::grpc++)
    else()
        target_link_libraries(mdq_client
                engine-multi-device-queue-client
                _c_dataengine
                _c_mindrecord
                mindspore
                mindspore::protobuf
                ${PYTHON_LIBRARIES}
                mindspore_gvar
                ${SECUREC_LIBRARY}
                pthread
                -Wl,--no-as-needed
                mindspore::grpc++)
    endif()

endif()
