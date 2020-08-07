add_library(graph_pass_mid OBJECT
        format_trans_pass.cc
        isolated_node_remove_pass.cc
        model_input_format_preprocess_pass.cc
        topological_sort_pass.cc
        unused_node_remove_pass.cc
        )
