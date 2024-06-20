if(DEFINED ENV{ATB_MODEL_HOME_PATH})
    set(ATB_MODEL_HOME_PATH $ENV{ATB_MODEL_HOME_PATH})
else()
    return()
endif()

include_directories(${ATB_MODEL_HOME_PATH})
include_directories(${ATB_MODEL_HOME_PATH}/atb_framework/core)
include_directories(${ATB_MODEL_HOME_PATH}/include)
include_directories(${ATB_MODEL_HOME_PATH}/atb_framework/core/include)
include_directories(${ATB_MODEL_HOME_PATH}/../../../ascend-transformer-boost/output/atb/cxx_abi_0/include)
link_directories(${ATB_MODEL_HOME_PATH}/output/atb_models/lib)

if("${ENABLE_HIDDEN}" STREQUAL "OFF")
    string(REPLACE " -Werror " " " CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REPLACE " -fvisibility=hidden" " -fvisibility=default" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()


if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    set(CMAKE_CXX_FLAGS_RELEASE "$ENV{CXXFLAGS} -Wno-user-defined-warnings -Wno-inconsistent-missing-override \
        -Wno-overloaded-virtual -Wno-unused-const-variable -Wno-pessimizing-move")
endif()

file(GLOB_RECURSE MS_TRANSFORMER_BOOST_910B RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "./llama_boost.cc"
        )

set_property(SOURCE ${MS_TRANSFORMER_BOOST_910B} PROPERTY COMPILE_DEFINITIONS
        SUBMODULE_ID=mindspore::SubModuleId::SM_TRANSFORMER_BOOST)

if(ENABLE_D OR ENABLE_ACL)
    add_library(ms_atb_boost SHARED ${MS_TRANSFORMER_BOOST_910B})

    target_link_libraries(ms_atb_boost PRIVATE mindspore_backend mindspore_core mindspore_common)
    target_link_libraries(ms_atb_boost PRIVATE mindspore_shared_lib)
    target_link_libraries(ms_atb_boost PRIVATE proto_input mindspore::protobuf)
    target_link_libraries(ms_atb_boost PRIVATE securec d_collective)
    target_link_libraries(ms_atb_boost PRIVATE mindspore::ssl mindspore::crypto)

    target_link_libraries(ms_atb_boost PRIVATE libatb_speed_core.so)
    target_link_libraries(ms_atb_boost PRIVATE libatb_speed_layers.so)
    target_link_libraries(ms_atb_boost PRIVATE libatb_speed_models.so)
    target_link_libraries(ms_atb_boost PRIVATE libatb_speed_torch.so)
endif()
