import os
import numpy as np
import onnxruntime as ort

import mindspore as ms
import mindspore.nn as nn
from mindspore import context
from mindspore import Tensor, mint, ops
from mindspore.train.serialization import export, convert_model
from mindspore.ops.auto_generate import SliceExt
from mindspore.ops.function.nn_func import batch_norm_ext


class InputNetTopK(nn.Cell):
    def construct(self, x):
        output = mint.topk(input=x, k=2)
        return output


def test_convert_model_with_topk():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test topk between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetTopK()
    x = [[0.5368, 0.2447, 0.4302, 0.9673],
         [0.4388, 0.6525, 0.4685, 0.1868],
         [0.3563, 0.5152, 0.9675, 0.8230]]
    ms_x = Tensor(x, dtype=ms.float32)
    mindir_name = "topk_net.mindir"
    export(net, ms_x, file_name=mindir_name, file_format="MINDIR")
    onnx_name = "topk_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./topk_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./topk_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expected = (np.array([[9.67299998e-01, 5.36800027e-01],
                              [6.52499974e-01, 4.68499988e-01],
                              [9.67499971e-01, 8.23000014e-01]], dtype=np.float32),
                    np.array([[3, 0], [1, 2], [2, 3]], dtype=np.int32))
        assert np.array_equal(output, expected), "topk not equal, please check"
        os.remove("./topk_net.onnx")
        os.remove("./topk_net.mindir")


class InputNetBitwiseAnd(nn.Cell):
    def construct(self, x, y):
        output = mint.bitwise_and(x, y)
        return output


def test_convert_model_with_bitwise_and():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test bitwise_and between ms and onnx
    Expectation: Successfully
    """
    if int((ort.__version__)[2:4]) < 18:
        return
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetBitwiseAnd()
    x = [0, 0, 1, -1, 1, 1, 1]
    ms_x = Tensor(x, dtype=ms.int16)
    y = [0, 1, 1, -1, -1, 2, 3]
    ms_y = Tensor(y, dtype=ms.int16)
    mindir_name = "bitwise_and_net.mindir"
    export(net, ms_x, ms_y, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "bitwise_and_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./bitwise_and_net.onnx"):
        np_x = np.array(x, dtype=np.int16)
        np_y = np.array(y, dtype=np.int16)
        session = ort.InferenceSession("./bitwise_and_net.onnx")
        output = session.run(None, {'inputs0': np_x, 'inputs1': np_y})

        expected = np.array([0, 0, 1, -1, 1, 0, 1], dtype=np.int16)
        assert np.array_equal(output[0], expected), "bitwise_and not equal, please check"
        os.remove("./bitwise_and_net.onnx")
        os.remove("./bitwise_and_net.mindir")


class InputNetAtan(nn.Cell):
    def construct(self, x):
        output = mint.atan(x)
        return output


def test_convert_model_with_atan():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test atan between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetAtan()
    x = [1.0, 0.0]
    ms_x = Tensor(x, dtype=ms.float32)
    mindir_name = "atan_net.mindir"
    export(net, ms_x, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "atan_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./atan_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./atan_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expected = np.array([0.7853982, 0.0], dtype=np.float32)
        assert np.array_equal(output[0], expected), "atan not equal, please check"
        os.remove("./atan_net.onnx")
        os.remove("./atan_net.mindir")


class InputNetArgMax(nn.Cell):
    def construct(self, x):
        output = mint.argmax(x, dim=-1, keepdim=False)
        return output


def test_convert_model_with_argmax():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test argmax between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetArgMax()
    x = [[1, 20, 5], [67, 8, 9], [130, 24, 15]]
    ms_x = Tensor(x, dtype=ms.float32)
    mindir_name = "argmax_net.mindir"
    export(net, ms_x, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "argmax_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./argmax_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./argmax_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expected = np.array([1, 0, 0], dtype=np.int32)
        assert np.array_equal(output[0], expected), "argmax not equal, please check"
        os.remove("./argmax_net.onnx")
        os.remove("./argmax_net.mindir")


class InputNetClipScalar(nn.Cell):
    def construct(self, x, min_val, max_val):
        output = mint.clip(x, min=min_val, max=max_val)
        return output


def test_convert_model_with_clip_scalar():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test clip scalar between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetClipScalar()
    x = [[1., 25., 5., 7.], [4., 11., 6., 21.]]
    ms_x = Tensor(x, dtype=ms.float32)
    min_value = 5.0
    max_value = 20.0
    mindir_name = "clip_scalar_net.mindir"
    export(net, ms_x, min_value, max_value, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "clip_scalar_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./clip_scalar_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./clip_scalar_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expected = np.array([[5., 20., 5., 7.], [5., 11., 6., 20.]], dtype=np.float32)
        assert np.array_equal(output[0], expected), "clip scalar not equal, please check"
        os.remove("./clip_scalar_net.onnx")
        os.remove("./clip_scalar_net.mindir")


class InputNetClipTensor(nn.Cell):
    def construct(self, x, min_val, max_val):
        output = mint.clip(x, min=min_val, max=max_val)
        return output


def test_convert_model_with_clip_tensor():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test clip tensor between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetClipScalar()
    x = [[1., 25., 5., 7.], [4., 11., 6., 21.]]
    ms_x = Tensor(x, dtype=ms.float32)
    min_value = Tensor(5.0, dtype=ms.float32)
    max_value = Tensor(20.0, dtype=ms.float32)
    mindir_name = "clip_tensor_net.mindir"
    export(net, ms_x, min_value, max_value, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "clip_tensor_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./clip_tensor_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./clip_tensor_net.onnx")
        output = session.run(None, {'inputs0': np_x, 'inputs1': np.array(
            [5.0], dtype=np.float32), 'inputs2': np.array([20.0], dtype=np.float32)})

        expected = np.array([[5., 20., 5., 7.], [5., 11., 6., 20.]], dtype=np.float32)
        assert np.array_equal(output[0], expected), "clip tensor not equal, please check"
        os.remove("./clip_tensor_net.onnx")
        os.remove("./clip_tensor_net.mindir")


class InputNetPad(nn.Cell):
    def construct(self, x):
        output = mint.nn.functional.pad(x, [0, 2, 0, 0], mode='constant', value=0.0)
        return output


def test_convert_model_with_pad():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test pad between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetPad()
    x = [[1.0, 1.2], [2.3, 3.4], [4.5, 5.7]]
    ms_x = Tensor(x, dtype=ms.float32)
    mindir_name = "pad_net.mindir"
    export(net, ms_x, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "pad_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./pad_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./pad_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expected = np.array([[0., 0., 1., 1.2],
                             [0., 0., 2.3, 3.4],
                             [0., 0., 4.5, 5.7]], dtype=np.float32)
        assert np.array_equal(output[0], expected), "pad not equal, please check"
        os.remove("./pad_net.onnx")
        os.remove("./pad_net.mindir")


class InputNetSub(nn.Cell):
    def construct(self, x, y):
        output = mint.sub(x, y, alpha=1)
        return output


def test_convert_model_with_sub():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test sub between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetSub()
    x = [4, 5, 6]
    ms_x = Tensor(x, dtype=ms.float32)
    y = 1
    ms_y = Tensor(y, dtype=ms.int32)
    mindir_name = "sub_net.mindir"
    export(net, ms_x, ms_y, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "sub_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./sub_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        np_y = np.array(y, dtype=np.int32)
        session = ort.InferenceSession("./sub_net.onnx")
        output = session.run(None, {'inputs0': np_x, 'inputs1': np_y})

        expected = np.array([3., 4., 5.], dtype=np.float32)
        assert np.array_equal(output[0], expected), "sub not equal, please check"
        os.remove("./sub_net.onnx")
        os.remove("./sub_net.mindir")


class InputNetMatMul(nn.Cell):
    def construct(self, x, y):
        output = mint.matmul(x, y)
        return output


def test_convert_model_with_matmul():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test matmul between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetMatMul()
    x = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    ms_x = Tensor(x, dtype=ms.float32)
    y = np.arange(4 * 5).reshape(4, 5)
    ms_y = Tensor(y, dtype=ms.float32)
    mindir_name = "matmul_net.mindir"
    export(net, ms_x, ms_y, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "matmul_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./matmul_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        np_y = np.array(y, dtype=np.float32)
        session = ort.InferenceSession("./matmul_net.onnx")
        output = session.run(None, {'inputs0': np_x, 'inputs1': np_y})

        expected = np.array([[[70., 76., 82., 88., 94.],
                              [190., 212., 234., 256., 278.],
                              [310., 348., 386., 424., 462.]],
                             [[430., 484., 538., 592., 646.],
                              [550., 620., 690., 760., 830.],
                              [670., 756., 842., 928., 1014.]]], dtype=np.float32)
        assert np.array_equal(output[0], expected), "matmul not equal, please check"
        os.remove("./matmul_net.onnx")
        os.remove("./matmul_net.mindir")


class InputNetTranspose(nn.Cell):
    def construct(self, x, dim1, dim2):
        output = mint.transpose(x, dim1, dim2)
        return output


def test_convert_model_with_transpose():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test transpose between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetTranspose()
    x = [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]
    ms_x = Tensor(x, dtype=ms.float32)
    dim1 = 2
    dim2 = 1
    mindir_name = "transpose_net.mindir"
    export(net, ms_x, dim1, dim2, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "transpose_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./transpose_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./transpose_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expected = np.array([[[1, 4], [2, 5], [3, 6]], [[7, 10], [8, 11], [9, 12]]], dtype=np.float32)
        assert np.array_equal(output[0], expected), "transpose not equal, please check"
        os.remove("./transpose_net.onnx")
        os.remove("./transpose_net.mindir")


class InputNetSplitTensor(nn.Cell):
    def construct(self, x):
        output = mint.split(x, split_size_or_sections=3)
        return output


def test_convert_model_with_split_tensor():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test split tensor between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetSplitTensor()
    x = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    ms_x = Tensor(x, dtype=ms.float32)
    mindir_name = "split_net.mindir"
    export(net, ms_x, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "split_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./split_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./split_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expected = [np.array([0, 1, 2], dtype=np.float32), np.array(
            [3, 4, 5], dtype=np.float32), np.array([6, 7, 8], dtype=np.float32)]
        assert np.array_equal(output, expected), "split not equal, please check"
        os.remove("./split_net.onnx")
        os.remove("./split_net.mindir")


class InputNetAddExt(nn.Cell):
    def construct(self, x, y):
        output = mint.add(x, y, alpha=2)
        return output


def test_convert_model_with_add_ext():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test add_ext between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetAddExt()
    x = [0, 1, 2]
    ms_x = Tensor(x, dtype=ms.float32)
    y = [1, 2, 3]
    ms_y = Tensor(y, dtype=ms.float32)
    mindir_name = "add_ext_net.mindir"
    export(net, ms_x, ms_y, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "add_ext_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./add_ext_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        np_y = np.array(y, dtype=np.float32)
        session = ort.InferenceSession("./add_ext_net.onnx")
        output = session.run(None, {'inputs0': np_x, 'inputs1': np_y})

        expected = np.array([1, 3, 5], dtype=np.float32)
        assert np.array_equal(output[0], expected), "add_ext not equal, please check"
        os.remove("./add_ext_net.onnx")
        os.remove("./add_ext_net.mindir")


class InputNetSliceExt(nn.Cell):
    def __init__(self):
        super(InputNetSliceExt, self).__init__()
        self.slice_ext = SliceExt()
    def construct(self, x):
        output = self.slice_ext(x, 0, 0, 2, 1)
        return output


def test_convert_model_with_slice_ext():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test SliceExt between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetSliceExt()
    x = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    ms_x = Tensor(x, dtype=ms.float32)
    mindir_name = "slice_ext_net.mindir"
    export(net, ms_x, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "slice_ext_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./slice_ext_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./slice_ext_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expected = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        assert np.array_equal(output[0], expected), "slice_ext not equal, please check"
        os.remove("./slice_ext_net.onnx")
        os.remove("./slice_ext_net.mindir")


class InputNetBatchNormExt(nn.Cell):
    def construct(self, x):
        scale = Tensor(np.ones([2]), ms.float32)
        bias = Tensor(np.ones([2]), ms.float32)
        mean = Tensor(np.ones([2]), ms.float32)
        variance = Tensor(np.ones([2]), ms.float32)
        output = batch_norm_ext(x, mean, variance, scale, bias, False, 0.1, 1e-5)
        return output


def test_convert_model_with_batch_norm_ext():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test BatchNormExt between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetBatchNormExt()
    x = (3 * np.ones(16)).reshape(2, 2, 1, 4).astype(np.float32)
    ms_x = Tensor(x, dtype=ms.float32)
    mindir_name = "batchnorm_ext_net.mindir"
    export(net, ms_x, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "batchnorm_ext_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./batchnorm_ext_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./batchnorm_ext_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expect = np.array([2.99999])
        expected = expect.repeat(16).astype(np.float32).reshape((2, 2, 1, 4))
        assert np.allclose(output[0], expected, rtol=1e-4, atol=1e-4), "batchnorm_ext not equal, please check"
        os.remove("./batchnorm_ext_net.onnx")
        os.remove("./batchnorm_ext_net.mindir")


class InputNetBatchNorm(nn.Cell):
    def __init__(self):
        super(InputNetBatchNorm, self).__init__()
        self.batch_norm = ops.BatchNorm()
    def construct(self, x):
        scale = Tensor(np.ones([2]), ms.float32)
        bias = Tensor(np.ones([2]), ms.float32)
        mean = Tensor(np.ones([2]), ms.float32)
        variance = Tensor(np.ones([2]), ms.float32)
        output = self.batch_norm(x, scale, bias, mean, variance)[0]
        return output


def test_convert_model_with_batch_norm():
    """
    Feature: Convert mindir to onnx and infer by onnx
    Description: Test ExportMergeBatchNorm function with BatchNorm[0] between ms and onnx
    Expectation: Successfully
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    net = InputNetBatchNorm()
    x = (3 * np.ones(16)).reshape(2, 2, 1, 4).astype(np.float32)
    ms_x = Tensor(x, dtype=ms.float32)
    mindir_name = "batchnorm_net.mindir"
    export(net, ms_x, file_name=mindir_name, file_format='MINDIR')
    onnx_name = "batchnorm_net.onnx"
    convert_model(mindir_name, onnx_name, "ONNX")
    assert os.path.exists(mindir_name)
    assert os.path.exists(onnx_name)
    if os.path.isfile("./batchnorm_net.onnx"):
        np_x = np.array(x, dtype=np.float32)
        session = ort.InferenceSession("./batchnorm_net.onnx")
        output = session.run(None, {'inputs0': np_x})

        expect = np.array([2.99999])
        expected = expect.repeat(16).astype(np.float32).reshape((2, 2, 1, 4))
        assert np.allclose(output[0], expected, rtol=1e-4, atol=1e-4), "batchnorm not equal, please check"
        os.remove("./batchnorm_net.onnx")
        os.remove("./batchnorm_net.mindir")
