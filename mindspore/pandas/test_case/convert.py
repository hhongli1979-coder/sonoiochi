import pandas as pd
from typing import Tuple, List
from mindspore import Tensor



def to_tensor(df: pd.DataFrame) -> Tuple[Tensor, Tensor, List[Tensor]]:
    if df.index.dtype == 'O':
        raise ValueError("object type is not supported in data frame index!")
    if df.columns.dtype == 'O':
        raise ValueError("object type is not supported in data frame column!")
    for data_type in df.dtypes:
        if data_type == 'O':
            raise ValueError("object type is not supported in data frame!")
    index_tensor = Tensor(df.index.to_numpy())
    column_tensor = Tensor(df.columns.to_numpy())
    value_tensors = [Tensor(df[series].to_numpy()) for series in df]
    return index_tensor, column_tensor, value_tensors


def from_tensor(index_tensor: Tensor, column_tensor: Tensor, value_tensors: [List[Tensor]]) -> pd.DataFrame:
    if column_tensor.size != len(value_tensors):
        raise ValueError("column and values not match!")
    return pd.DataFrame({
        name: value.asnumpy()
        for name, value in zip(column_tensor.asnumpy(), value_tensors)
    }).set_index(index_tensor.asnumpy())
