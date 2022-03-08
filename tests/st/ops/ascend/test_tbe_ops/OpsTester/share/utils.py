import numpy as np


def _count_unequal_element(data_expected, data_me, rtol, atol):
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_expected) * rtol)
    loss_count = np.count_nonzero(greater)
    assert (loss_count / total_count) <= rtol, \
        "\ndata_expected_std:{0}\ndata_me_error:{1}\nloss:{2}". \
            format(data_expected[greater], data_me[greater], error[greater])


def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    if np.any(np.isnan(data_expected)):
        assert np.allclose(data_me, data_expected, data_me, rtol, atol, equal_nan=equal_nan)
    elif not np.allclose(data_me, data_expected, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert True


def get_padding_of_same_mode(input_shape, kernel_shape, stride_shape, dilation_shape=(1, 1)):
    input_height, input_width = input_shape
    kernel_height, kernel_width = kernel_shape
    stride_height, stride_width = stride_shape
    dilation_height, dilation_width = dilation_shape
    output_width = int(np.ceil(input_width / stride_width))
    output_height = int(np.ceil(input_height / stride_height))
    pad_height = max((output_height - 1) * stride_height + dilation_height * (kernel_height - 1) -
                     input_height + 1, 0)
    pad_width = max((output_width - 1) * stride_width + dilation_width * (kernel_width - 1) -
                    input_width + 1, 0)
    pad_top = int(pad_height / 2)
    pad_bottom = pad_height - pad_top
    pad_left = int(pad_width / 2)
    pad_right = pad_width - pad_left
    return pad_left, pad_right, pad_top, pad_bottom
