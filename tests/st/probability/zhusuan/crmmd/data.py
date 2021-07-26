""" -*- coding: utf-8 -*- """
import os
import numpy as np
import pandas as pd
from sklearn.utils import shuffle
from sklearn.preprocessing import MinMaxScaler

MAX_INT = np.iinfo(np.int32).max

def _series_to_supervised(data, n_in=1, n_out=1, dropnan=True):
    """
    reading data and pro-processing, get training data, validation data and test data for model.
    Args:
        data: Sequence of observations as a list or 2D NumPy array. Required.
        n_in (int, optional): Number of lag observations as input (X). Values may be between [1..len(data)].
        Defaults to 1.
        n_out (int, optional): Number of observations as output (y). Values may be between [0..len(data)-1].
        Defaults to 1.
        dropnan (bool, optional): Boolean whether or not to drop rows with NaN values. Defaults to True
    Returns:
        Pandas DataFrame of series framed for supervised learning.
    """

    # n_vars = 1 if type(data) is list else data.shape[1]
    n_vars = 1 if isinstance(data,list) else data.shape[1]
    df = pd.DataFrame(data)
    cols, names = list(), list()
    # input sequence (t-n, ... t-1)
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [('var%d(t-%d)' % (j+1, i)) for j in range(n_vars)]
    # forecast sequence (t, t+1, ... t+n)
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [('var%d(t)' % (j+1)) for j in range(n_vars)]
        else:
            names += [('var%d(t+%d)' % (j+1, i)) for j in range(n_vars)]
    # put it all together
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    # drop rows with NaN values
    if dropnan:
        agg.dropna(inplace=True)
    return agg


def load_exp_data(dataname='pm25', window_szie=15, prediction_window_size=1, fractions=[0.6,0.2,0.2], \
    isshuffle=True, isscaler=True):
    """
    reading data and pro-processing, get training data, validation data and test data for model.
    Args:
        dataname (str, optional): the name of dataset, eg: 'pm25', 'bike_sharing', 'air_quality', 'metro_traffic'.
        window_size (int, optional): Number of lag observations as input. Defaults to 15.
        prediction_window_size (int, optional): Prediction window size. Defaults to 10.
        fractions: (list, optional): the training data, test data and validation data ratio, Defaults to [0.6,0.2,0.2].
        is_shuffle (bool, optional): whether to shuffle the raw data. Defaults to True.
        is_scaler: (bool, optional): whether to scale the raw data. Defaults to True.
    Returns:
        a splitted dataset(NumPy array): train_data, train_label, test_data, test_label,
        validation_data, validation_label
    """
    data_dir = os.path.join(os.path.dirname(__file__), './exp_data/')
    data_path = data_dir + dataname + '.csv'
    data = pd.read_csv(data_path)
    print('load data from {:}'.format(data_path))
    data = pd.DataFrame(data)
    raw_values = data.values
    features = raw_values.shape[-1]
    raw_values = raw_values.astype('float32')
    reframed = _series_to_supervised(raw_values, window_szie, prediction_window_size)
    # drop extra features at the forecast sequence
    for i in range(prediction_window_size):
        reframed.drop(reframed.columns[-(features+i):-(i+1)], axis=1, inplace=True)
    if isshuffle:
        reframed = shuffle(reframed, random_state=2)
    scaler = MinMaxScaler(feature_range=(0, 1))
    if isscaler:
        reframed = scaler.fit_transform(reframed.values)
    else:
        reframed = reframed.values
    train_num = int(reframed.shape[0] * fractions[0])
    test_num = int(reframed.shape[0] * fractions[1])
    train_values = reframed[:train_num, :]
    test_values = reframed[train_num:(train_num+test_num), :]
    val_values = reframed[(train_num+test_num):, :]
    train_data, train_label = train_values[:, :-prediction_window_size], train_values[:, -prediction_window_size:]
    test_data, test_label = test_values[:, :-prediction_window_size], test_values[:, -prediction_window_size:]
    val_data, val_label = val_values[:, :-prediction_window_size], val_values[:, -prediction_window_size:]
    # reconstruct the data-set into the data format that meets pytorch LSTM: [data_length,time-steps,features]
    train_data = train_data.reshape((train_data.shape[0], window_szie, -1))
    test_data = test_data.reshape((test_data.shape[0], window_szie, -1))
    val_data = val_data.reshape((val_data.shape[0], window_szie,-1))
    return train_data, train_label, test_data, test_label, val_data, val_label, scaler

class DatasetGenerator:
    def __init__(self, x, y):
        self.data = x
        self.label = y

    def __getitem__(self, index):
        return self.data[index], self.label[index]

    def __len__(self):
        return len(self.data)
