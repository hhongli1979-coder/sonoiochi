import numpy as np

np.random.seed(1234)
PROFLING_LEVEL = 'level0'
ASYNC_OP = False
#int8、int16、int32、int64、fp16、fp32、bfp16
TYPES_LIST = {'int8': np.int8,
              'int16': np.int16,
              'int32': np.int32,
              'int64': np.int64,
              'fp16': np.float16,
              'fp32': np.float32,
              'bfp16': np.float16 # numpy do not support bf16         
              }

def print_result(size, average_time, dev_bytes, host_bytes, result=True):
    """the print_result function"""
    band_GB = size / average_time / 1000
    print("data_size(Bytes): | aveg_time(us): | alg_bandwidth(GB/s): | check_result: | device memory(Byte) | host memory(MB)")
    print(format(size, ' <19d'), format(average_time, ' <16.2f'), format(band_GB, ' <22.5f'),format("success", ' <15s'), format(dev_bytes, ' <21d'), format(host_bytes / 1024 / 1024, ' <16.2f'))

def get_dtype(data_type, data_size):
    """the get_dtype function"""
    dtype = TYPES_LIST.get(data_type, None)
    if dtype is None:
        raise ValueError("The input args args.dtype should be efficient, but got '{data_type}'.")
    if data_size % dtype().itemsize != 0:
        raise ValueError("The input args data_size should be efficient, but got '{data_size}'.")
    return dtype
