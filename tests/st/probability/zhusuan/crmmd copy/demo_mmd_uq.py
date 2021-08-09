# Copyright 2020 Huawei Technologies Co., Ltd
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
# ============================================================================
"""The demo of crmmd"""
import argparse
import mindspore.nn.probability.zhusuan as zs
import mindspore.nn.probability.zhusuan.toolkit.time_series as ts
# from mindspore.nn.probability.zhusuan.toolkit.time_series import CRMMD
# from mindspore.nn.probability.zhusuan.toolkit.crmmd.time_series import CRMMD
from data import load_exp_data

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run forecaster.')
    parser.add_argument('--kernel_type', default='LSTM')
    parser.add_argument('--dropout_rate', type=float, default=0.4)
    parser.add_argument('--window_size', type=int, default=5)
    parser.add_argument('--prediction_window_size', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=800)
    parser.add_argument('--epochs_mmd', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=4096)
    parser.add_argument('--fractions', default=[0.7, 0.2, 0.1])
    parser.add_argument('--hiddens', default=[128, 64])
    parser.add_argument('--data_name', default='metro_traffic')
    parser.add_argument('--confidence', type=int, default=90)
    args = parser.parse_args(args=[])
    train_data, train_label, test_data, test_label, val_data, val_label, sc = load_exp_data(
        args.data_name, args.window_size, args.prediction_window_size, args.fractions)
    # print(train_data.shape,train_label.shape)
    print('The CRMMD model starts running')
    my_crmmd = ts.CRMMD(args.kernel_type, train_data.shape[-1],args.hiddens, args.prediction_window_size, \
        args.dropout_rate, epochs_hnn=args.epochs, epochs_mmd=args.epochs_mmd, batch_size=args.batch_size)
    my_crmmd.fit(train_data, train_label, val_data, val_label)
    pi_low, pi_up, rmse, cali_error = my_crmmd.evaluation_model_acc(
        sc, test_data, test_label, confidence=args.confidence)
    ecpe, epiw = my_crmmd.evaluation_model_calibration(
        sc, test_data, test_label)

    result = {
        'pis_low': pi_low,
        'pis_up': pi_up,
        'rmse': rmse,
        'cali_error': cali_error,
        'ECPE': ecpe,
        'EPIW': epiw
    }

    print('rmse:{}, calibration error:{}, ECPE:{}, EPIW:{}'.format(
        result['rmse'], result['cali_error'], result['ECPE'], result['EPIW']))
