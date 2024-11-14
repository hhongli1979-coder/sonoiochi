import onnx
from onnx import TensorProto, helper


class OnnxNet():
    def __init__(self):
        super(OnnxNet, self).__init__()
        self.model_input_name = "input"
        self.model_inputs = [helper.make_tensor_value_info(self.model_input_name, TensorProto.FLOAT, [-1, -1, -1, -1])]
        self.nodes = []
        self.initializers = []
        self.index = 0

    def build_transpose(self, input_node_name):
        node_output_name = "transpose"
        transpose = helper.make_node(
            "Transpose",
            name="transpose_" + str(self.index),
            inputs=[input_node_name, "perm"],
            outputs=[node_output_name],
        )
        initializer = helper.make_tensor("perm", TensorProto.INT64, [4], [0, 1, 3, 2])
        self.nodes.append(transpose)
        self.initializers.append(initializer)
        self.index += 1
        return node_output_name

    def build(self):
        # Create Nodes
        output = self.build_transpose(self.model_input_name)
        # End create nodes
        outputs = [helper.make_tensor_value_info(output, TensorProto.FLOAT, [])]
        graph = helper.make_graph(
            nodes=self.nodes,
            name="model_op",
            inputs=self.model_inputs,
            outputs=outputs,
            initializer=self.initializers
        )
        op = onnx.OperatorSetIdProto()
        op.version = 13
        onnx_model = helper.make_model(graph, opset_imports=[op])
        return onnx_model


model = OnnxNet()
onnx.save(model.build(), "model_op.onnx")
print("========== test single op success ==========")
