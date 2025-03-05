include(${CMAKE_SOURCE_DIR}/cmake/graphengine_variables.cmake)

# AICPU
add_subdirectory(aicpu/aicpu_ops)

# PyBoost & Aclnn
file(GLOB_RECURSE PYBOOST_SCRS pyboost/*.cc)
file(GLOB_RECURSE OPAPI_SCRS opapi/*.cc)
file(GLOB_RECURSE AVAIL_SCRS availability/*.cc)
set(ASCEND_KERNEL_SRC ${PYBOOST_SCRS} ${OPAPI_SCRS} ${AVAIL_SCRS})

# ATB
if(EXISTS ${ASCEND_NNAL_ATB_PATH})
    include_directories(${ASCEND_NNAL_ATB_PATH}/include)
    file(GLOB_RECURSE ATB_SCRS atb/*.cc)
    set(ASCEND_KERNEL_SRC ${ASCEND_KERNEL_SRC} ${ATB_SCRS})
endif()

set_property(SOURCE ${ASCEND_KERNEL_SRC}
        PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_KERNEL)
add_library(mindspore_ops_ascend STATIC ${ASCEND_KERNEL_SRC})