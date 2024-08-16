file(GLOB_RECURSE _TRANSFORMER_BOOST_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    "transformer_boost.cc"
)

file(GLOB TRANSFORMER_BOOST_SRC_FILES "*.cc")
set_property(SOURCE ${TRANSFORMER_BOOST_SRC_FILES} PROPERTY COMPILE_DEFINITIONS
                SUBMODULE_ID=mindspore::SubModuleId::SM_TRANSFORMER_BOOST)

if("${ENABLE_HIDDEN}" STREQUAL "OFF" AND NOT MSVC)
    string(REPLACE " -Werror " " " CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REPLACE " -fvisibility=hidden" " -fvisibility=default" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

add_library(_mindspore_pipeline_transformer_boost_obj OBJECT ${_TRANSFORMER_BOOST_SRC_FILES})