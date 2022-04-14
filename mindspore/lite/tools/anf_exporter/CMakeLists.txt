file(GLOB_RECURSE ANF_EXPORTER_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        *.cc
        )
set_property(SOURCE ${ANF_EXPORTER_SRC_LIST} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)
add_library(anf_exporter_mid OBJECT
        ${ANF_EXPORTER_SRC_LIST}
        )

target_link_libraries(anf_exporter_mid PUBLIC mindspore::opencv_core
                                              mindspore::flatbuffers
                                              mindspore::protobuf)
add_dependencies(anf_exporter_mid fbs_src)
add_dependencies(anf_exporter_mid fbs_inner_src)
