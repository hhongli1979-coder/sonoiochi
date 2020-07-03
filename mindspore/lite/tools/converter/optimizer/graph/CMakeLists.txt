add_library(graph_pass_mid OBJECT
        ${CMAKE_CURRENT_SOURCE_DIR}/unused_node_remove_pass.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/isolated_node_remove_pass.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/format_fullop_trans_pass.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/model_input_format_preprocess_pass.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/onnx_unused_node_remove_pass.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/onnx_unused_quant_param_remove_pass.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/onnx_bn_node_output_reduce_pass.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/onnx_unquant_node_quant_param_fill_pass.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/tf_format_trans_pass.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/format_trans_pass.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/format_trans_quant_param_fill_pass.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/dtype_trans_pass.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/topological_sort_pass.cc)
