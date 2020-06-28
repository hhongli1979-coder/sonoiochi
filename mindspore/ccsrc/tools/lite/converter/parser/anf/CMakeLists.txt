file(GLOB_RECURSE ANF_SRC_LIST ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)

add_library(anf_parser_mid OBJECT
        ${ANF_SRC_LIST}
        )

#add_dependencies(anf_parser_mid onnx_proto)
#target_link_libraries(anf_parser_mid onnx_proto)
