# Copyright 2022 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================


"""
Testing Truncate Python API
"""

from os import truncate
import numpy as np
import time
import torchtext.transforms as T
from mindspore import log as logger
import mindspore.dataset as ds
from torch.utils import data
import mindspore.dataset.text as text
text_file = "/home/user05/huhongxiang/10_Data/mindspore/tests/ut/data/dataset/testTextFileDataset/3.txt"

def test_truncate_len_than_max():
    """
    Feature: Truncate op
    Description: Test Truncate op using str as the input
    Expectation: Output is equal to the expected output
    """
    op = text.Truncate(3)
    input1 = ["1", "2", "3", "4", "5"]
    result1 = op(input1)
    expect1 = (["1", "2", "3"])
    assert np.array_equal(result1, expect1)


def test_truncate_len_less_max():
    """
    Feature: Truncate op
    Description: Test Truncate op using str as the input
    Expectation: Output is equal to the expected output
    """
    op = text.Truncate(6)
    input1 = ["1", "2", "3", "4", "5"]
    result1 = op(input1)
    expect1 = (["1", "2", "3", "4", "5"])
    assert np.array_equal(result1, expect1)


def test_truncate_string():
    """
    Feature: Truncate op
    Description: Test Truncate op using str as the input
    Expectation: Output is equal to the expected output
    """
    op = text.Truncate(3)
    input1 = ['h', 'e', 'l', 'l', 'o']
    result1 = op(input1)
    expect1 = (['h', 'e', 'l'])
    assert np.array_equal(result1, expect1)


def test_truncate_int():
    """
    Feature: Truncate op
    Description: Test Truncate op using int as the input
    Expectation: Output is equal to the expected output
    """
    op = text.Truncate(3)
    input1 = [1, 2, 3, 4, 5]
    result1 = op(input1)
    expect1 = ([1, 2, 3])
    assert np.array_equal(result1, expect1)


def test_truncate_strings():
    """
    Feature: Truncate op
    Description: Test Truncate op using strings as the input
    Expectation: Output is equal to the expected output
    """
    op = text.Truncate(3)
    input1 = ['hello', 'hhx', 'lxy', 'zzh', 'zyy']
    result1 = op(input1)
    expect1 = (['hello', 'hhx', 'lxy'])
    assert np.array_equal(result1, expect1)


def test_truncate_2D():
    """
    Feature: Truncate op
    Description: Test Truncate op using str as the input
    Expectation: Output is equal to the expected output
    """
    op = text.Truncate(2)
    input1 = [['1', '2', '3', '4'], ['5', '6', '7', '8'],
              ['1', '4', '6', '0'], ['2', '4', '6', '9']]
    result1 = op(input1)
    expect1 = ([['1', '2'],     ['5', '6'],     ['1', '4'],     ['2', '4']])
    assert np.array_equal(result1, expect1)


def compare(in1,length, out1):
    data = ds.NumpySlicesDataset({"s1": [in1]})
    data = data.map(operations=text.Truncate(length), input_columns=["s1"])
    data = data.map(input_columns=["s1"], operations=text.Truncate(length))
    for d in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        np.testing.assert_array_equal(out1, d["s1"])

def test_truncate_pipeline():
    """
    Feature: Truncate op
    Description: Test Truncate op basic usage pipeline
    Expectation: Output is equal to the expected output
    """
    compare(in1=[1, 2, 3, 4, 5], length=3, out1=[1, 2, 3])
    compare(in1=[1, 2, 3, 4, 5], length=6, out1=[1, 2, 3, 4, 5])
    compare(in1=[b'1', b'2', b'3', b'4', b'5'],length=3,out1=[b'1', b'2', b'3'])
    compare(in1=[b'hello', b'hhx', b'lxy', b'zzh', b'zyy'], length=3, out1=[b'hello', b'hhx', b'lxy'])
    compare(in1=[[b'1', b'2', b'3', b'4'], [b'5', b'6', b'7', b'8'],
              [b'1', b'4', b'6', b'0'], [b'2', b'4', b'6', b'9']], length=2,
               out1=[[b'1', b'2'],[b'5', b'6'], [b'1', b'4'], [b'2', b'4']])
  
    
def test_truncate_parameter_error():
    """
    Feature:Truncate Op.
    Description: Test input parameter Error
    Expectation: throw ValueError,TypeError exception.
    """
    try:
        _ = text.Truncate(-1)
    except ValueError as error:
        logger.info("Got an exception in Truncate: {}".format(str(error)))
        assert "Input data is not within the required interval of [0, 2147483647]." in str(error)
    try:
        _ = text.Truncate('a')
    except TypeError as error:
        logger.info("Got an exception in Truncate: {}".format(str(error)))
        assert "Argument data with value a is not of type [<class 'int'>], but got <class 'str'>." in str(error)


def test_truncate_input_type_error():
  """
  Feature: Truncate op
  Description: Test Truncate input with error type
  Expectation: RuntimeError is raised as expected
  """
  input = [[1.0, 2.0, 3.0, 4.0, 5.0]]
  dataset = ds.NumpySlicesDataset(data = input, column_names=["text"], shuffle=False)
  out = text.Truncate(5)
  dataset = dataset.map(operations=out, input_columns=["text"])
  try:
    i=0
    for d in dataset.create_dict_iterator(num_epochs=1, output_numpy=True):
        i+=1
  except RuntimeError:
    pass


def test_perf_truncate_perf_eager_compare():
    """
    Feature: Test truncate performance.
    Description: Test truncate time perfermance.
    Expectation: success.
    """
    print()
    print("test_perf_truncate_perf_eager_compare")
    out_mindspore = test_perf_truncate_pipeline_mindspore_001()
    out_pytorch = test_perf_truncate_pipeline_torch_002()
    print("out_mindspore:", out_mindspore, "out_pytorch:", out_pytorch)
    assert (out_mindspore <= out_pytorch)


def test_perf_truncate_pipeline_mindspore_001():
    """ mindspore eager mode perf testcase:truncate op"""
    total_time = 0
    textform = []
    file = open(text_file, 'r')
    for line in file.readlines():
        culLine = line.strip().split(" ")
        strLine = map(str,culLine)
        textform.append(list(strLine))
    file.close
    
    dataset = ds.NumpySlicesDataset(textform, column_names=["text"], shuffle=False)
    truncate_op = text.Truncate(4)
    dataset = dataset.map(operations=truncate_op, input_columns=["text"], num_parallel_workers=8)
    start_time = int(round(time.time()*1000))
    i = 0
    for _ in dataset.create_dict_iterator(num_epochs=1, output_numpy=True):
      i+=1
    end_time = int(round(time.time()*1000))
    total_time += end_time - start_time
    print("***MINDSPORE***The Truncate total_time diff is  {} ******".format(end_time - start_time))
    return total_time


class Mydataset(data.Dataset):
  def __init__(self,text_array):
    self.text_array = text_array
  def __getitem__(self, index):
    return self.text_array[index] 
  def __len__(self):
    return  len(self.text_array) 

def test_perf_truncate_pipeline_torch_002():
  total_time = 0
  textform = []
  file = open(text_file, 'r')
  for line in file.readlines():
    culLine = line.strip().split(" ")
    strLine = map(str,culLine)
    textform.append(list(strLine))
  file.close

  dataset = Mydataset(textform)
  loader = data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8)
  start_time = int(round(time.time()*1000))
  truncate = T.Truncate(5)
  i = 0
  for index in loader:
    truncate(list(index[0]))
    i+=1
  end_time = int(round(time.time()*1000))
  total_time += end_time - start_time
  print("***PYTORCH***The Truncate total_time diff is  {} ******".format(end_time - start_time))
  return total_time



if __name__ == "__main__":
    test_truncate_len_than_max
    test_truncate_len_less_max
    test_truncate_string
    test_truncate_int
    test_truncate_strings
    test_truncate_2D
    test_truncate_pipeline
    test_truncate_parameter_error
    test_truncate_input_type_error
    test_perf_truncate_perf_eager_compare
    