import os
import numpy as np
import onnxruntime as ort

import mindspore as ms
import mindspore.nn as nn
from mindspore import context
from mindspore import Tensor, mint
from mindspore.train.serialization import export, convert_model
from mindspore.ops.auto_generate import SliceExt


class InputNetSliceExt(nn.Cell):
    def construct(x):
        output = SliceExt()(x, 0, 0, 2, 1)
        return output


def test_convert_model_with_sliceExt():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test SliceExt between ms ans onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetSliceExt()
    x = [[1, 2, 3],[4, 5, 6],[7, 8, 9]]
    ms_x = Tensor(x, dtype=ms.float32)
    mindir_name = "slice_ext_net.mindir"
    export(net, ms_x, file_name=mindir_name, file_format="MINDIR")
    onnx_name = "slice_ext_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./slice_ext_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./slice_ext_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expected = (np.array([[9.67299998e-01, 5.36800027e-01],
                              [6.52499974e-01, 4.68499988e-01],
                              [9.67499971e-01, 8.23000014e-01]], dtype=np.float32),
                    np.array([[3, 0], [1, 2], [2, 3]], dtype=np.int32))
        assert np.array_equal(output, expected), "topk not equal, please check"
        os.remove("./slice_ext_net.onnx")
        os.remove("./slice_ext_net.mindir")

class InputNetBatchNormExt(nn.Cell):
    def construct(x):
        scale = Tensor(np.ones([2]), mindspore.float32)
        bias = Tensor(np.ones([2]), mindspore.float32)
        mean = Tensor(np.ones([2]), mindspore.float32)
        variance = Tensor(np.ones([2]), mindspore.float32)
        output = BatchNormExt(x, scale, bias, mean, variance, False, 0.1, 1e-5)
        return output


def test_convert_model_with_BatchNormExt():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test BatchNormExt between ms ans onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetBatchNormExt()
    x = Tensor((3 * np.ones(16)).reshape(2, 2, 1, 4).astype(np.float32))
    mindir_name = "batchnorm_ext_net.mindir"
    export(net, x, file_name=mindir_name, file_format="MINDIR")
    onnx_name = "batchnorm_ext_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./batchnorm_ext_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./batchnorm_ext_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expected = (np.array([[9.67299998e-01, 5.36800027e-01],
                              [6.52499974e-01, 4.68499988e-01],
                              [9.67499971e-01, 8.23000014e-01]], dtype=np.float32),
                    np.array([[3, 0], [1, 2], [2, 3]], dtype=np.int32))
        assert np.array_equal(output, expected), "topk not equal, please check"
        os.remove("./batchnorm_ext_net.onnx")
        os.remove("./batchnorm_ext_net.mindir")
