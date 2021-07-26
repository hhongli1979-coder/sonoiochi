""" -*- encoding: utf-8 -*-
The crmmd is the implentation of paper
'Calibrated Reliable Regression using Maximum Mean Discrepancy'
https://arxiv.org/abs/2006.10255 """
import numpy as np
# from numpy import *
from sklearn.metrics import mean_squared_error
import scipy.stats as st
from base_rnn import RNNBase
from base import BaseModel
from utility import NLLLoss, MMDLoss, WithMMDLossCell, WithNLLLossCell
import mindspore
from mindspore import dataset as ds
from mindspore import nn, context
from mindspore import Tensor
from mindspore.nn import TrainOneStepCell
from mindspore import dtype as mstype
from data import DatasetGenerator

context.set_context(mode=context.GRAPH_MODE, device_target="GPU", device_id=0)
# context.set_context(mode=context.GRAPH_MODE, device_target="CPU")


class CRMMD(BaseModel):
    """CRMMD forecaster for uncertainty prediction.

    Args:
        kernel_type (str, optional): Type of recurrent net. Defaults to 'LSTM'.
        input_size (int, optional): Size of rnn input features. Defaults to 128.
        hidden_sizes (list, optional): Number of hidden units per layer. Defaults to [128,64].
        prediction_window_size (int, optional): Prediction window size. Defaults to 1.
        activation (str,optional): The activation func to use. Can be either ``'tanh'`` or ``'relu'``.
        Default: ``'relu'``
        dropout_rate (float, optional): Defaults to 0.2.
        variance (bool, optional): Whether to add a variance item at the last layer to indicate uncertainty.
        Default to True
        lr (float, optional): Learning rate. Defaults to 0.0002.
        weight_decay (float, optional): Weight decay. Defaults to 1e-4.
        grad_clip (int, optional): Gradient clipping. Defaults to 10.
        epochs_hnn (int, optional): Upper epoch limit for the first training phase (HNN). Defaults to 500.
        epochs_mmd (int, optional): Upper epoch limit for the second training phase (MMD). Defaults to 100.
        batch_size (int, optional): Batch size. Defaults to 1024.
        window_size (int, optional): LSTM input sequence length. Defaults to 15.
        model_path (str, optional): The path to save or load model. Defaults to './model'.
        seed (int, optional): Seed. Defaults to 1111.

    Attributes:
        model: HNN model.
    """

    def __init__(
            self,
            kernel_type='LSTM',
            input_size=128,
            hidden_sizes=[128, 64],
            prediction_window_size=1,
            dropout_rate=0.2,
            variance=True,
            lr=0.001,
            weight_decay=1e-3,
            epochs_hnn=500,
            epochs_mmd=100,
            batch_size=1024,
            model_path='./model',
            seed=1111):
        super().__init__()

        self.kernel_type = kernel_type
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.variance = variance
        self.dropout_rate = dropout_rate
        self.prediction_window_size = prediction_window_size
        # self.device = torch.device(
        #     'cuda' if torch.cuda.is_available() else 'cpu')
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs_hnn = epochs_hnn
        self.epochs_mmd = epochs_mmd
        self.model_path = model_path
        self.seed = seed
        mindspore.set_seed(seed)
        self.rnn_model = RNNBase(kernel_type, input_size,
                                 hidden_sizes, prediction_window_size, dropout_rate, variance)
        self.model = None

    def fit(self,
            train_data,
            train_label,
            val_data,
            val_label):
        """Train the LSTM model.

        Args:
            train_data (numpy array): The 3-D input sequence (n_samples,window_size,n_features)
            train_label (numpy array): The 2-D input sequence (n_samples,prediction_window_size)
            val_data (numpy array): The 3-D input sequence (n_samples,window_size,n_features)
            val_label (numpy array): The 2-D input sequence (n_samples,prediction_window_size)
        Attributes:
            model: a trained model to save to model_path/checkpoint.pt.
        """
        # os.makedirs(self.model_path, exist_ok=True)
        dataset_generator = DatasetGenerator(train_data, train_label)
        train_dataset = ds.GeneratorDataset(dataset_generator, column_names=[
                                            'data', 'label'], shuffle=False)
        train_loader = train_dataset.batch(self.batch_size)
        dataset_generator = DatasetGenerator(val_data, val_label)
        val_dataset = ds.GeneratorDataset(dataset_generator, column_names=[
                                          'data', 'label'], shuffle=False)
        valid_loader = val_dataset.batch(self.batch_size)
        self.train_losses = []
        self.valid_losses = []
        net_nll_loss = NLLLoss()
        net_with_nll_loss = WithNLLLossCell(self.rnn_model, net_nll_loss)
        net_mmd_loss = MMDLoss()
        net_with_mmd_loss = WithMMDLossCell(self.rnn_model, net_mmd_loss)
        opt_hnn = nn.Adam(self.rnn_model.trainable_params(),
                          self.lr, weight_decay=self.weight_decay)
        # opt_mmd = nn.Adam(self.rnn_model.get_var.trainable_params(),self.lr,weight_decay=self.weight_decay)
        opt_mmd = nn.Adam(self.rnn_model.trainable_params(),
                          self.lr, weight_decay=self.weight_decay)
        train_network_hnn = TrainOneStepCell(net_with_nll_loss, opt_hnn)
        train_network_hnn.set_train()
        train_network_mmd = TrainOneStepCell(net_with_mmd_loss, opt_mmd)
        train_network_mmd.set_train()

        # the first step with HNN
        for epoch in range(1, self.epochs_hnn + 1):
            train_batch_losses = []
            valid_batch_losses = []
            for data in train_loader.create_dict_iterator():
                train_x = Tensor(data['data'], mstype.float32)
                train_y = Tensor(data['label'], mstype.float32)
                loss = train_network_hnn(train_x, train_y)
                train_batch_losses.append(loss.asnumpy())

            self.rnn_model.set_train(False)  # prep model for evaluation
            for data in valid_loader.create_dict_iterator():
                val_x = Tensor(data['data'], mstype.float32)
                val_y = Tensor(data['label'], mstype.float32)
                # forward pass: compute predicted outputs by passing inputs to the model
                output, log_var = self.rnn_model(val_x)
                # calculate the loss
                loss = NLLLoss()(val_y, output, log_var)
                # record validation loss
                valid_batch_losses.append(loss.asnumpy())

            # print training/validation statistics
            # calculate average loss over an epoch
            train_loss = np.average(train_batch_losses)
            valid_loss = np.average(valid_batch_losses)
            self.train_losses.append(train_loss)
            self.valid_losses.append(valid_loss)
            if epoch % 20 == 0:
                print(
                    f'epoch for HNN: {epoch:} -> train_loss: {train_loss:.5f}, valid_loss: {valid_loss:.5f}')
        # the second step with mmd
        for epoch in range(1, self.epochs_mmd + 1):
            train_batch_losses = []
            valid_batch_losses = []
            for data in train_loader.create_dict_iterator():
                train_x = Tensor(data['data'], mstype.float32)
                train_y = Tensor(data['label'], mstype.float32)
                loss = train_network_mmd(train_x, train_y)
                train_batch_losses.append(loss.asnumpy())

            self.rnn_model.set_train(False)  # prep model for evaluation
            for data in valid_loader.create_dict_iterator():
                val_x = Tensor(data['data'], mstype.float32)
                val_y = Tensor(data['label'], mstype.float32)
                # forward pass: compute predicted outputs by passing inputs to the model
                output, log_var = self.rnn_model(val_x)
                # calculate the loss
                # loss = mmd_loss()(val_y, output)
                loss = MMDLoss()(val_y, output, log_var)
                # record validation loss
                valid_batch_losses.append(loss.asnumpy())

            # print training/validation statistics
            # calculate average loss over an epoch
            train_loss = np.average(train_batch_losses)
            valid_loss = np.average(valid_batch_losses)
            self.train_losses.append(train_loss)
            self.valid_losses.append(valid_loss)
            if epoch % 10 == 0:
                print(
                    f'epoch for MMD: {epoch:} -> train_loss: {train_loss:.5f}, valid_loss: {valid_loss:.5f}')

    def evaluation_model_acc(self, scaler, test_data, test_label, confidence=95):
        """Get predictive intervals and evaluation scores.

        Args:
            scaler: receive the scaler of data loader
            test_data (numpy array): The 3-D input sequence (n_samples,window_size,n_features)
            test_label (numpy array): The 2-D input sequence (n_samples,prediction_window_size)
            t (optional, int):  the forecasting horizon, default to 1
            confidence (optional, int): the confidence of predictive intervals.
                Default to 95, output 95% predictive intervals.
        Returns:
            PIs (two numpy arrays): the lower bound and the upper bound arrays of the predictive intervals
            for test data.
            rmse (float): the rmse of predictions.
            calibration error (float): the uncertainty evaluation score for test data.

        """
        test_data, test_label = Tensor(
            test_data, mstype.float32), Tensor(test_label, mstype.float32)
        self.rnn_model.set_train(False)
        pre_mean, logvar = self.rnn_model(test_data)
        pre_mean, logvar = pre_mean.asnumpy(), logvar.asnumpy()
        test_data, test_label = test_data.asnumpy(), test_label.asnumpy()
        pre_std = np.sqrt(np.exp(logvar))
        # recover raw data
        if scaler:
            inversed = scaler.inverse_transform(np.concatenate(
                (test_data.reshape(test_data.shape[0], -1), test_label), 1))
            test_label = inversed[:, -test_label.shape[1]:]
            inversed = scaler.inverse_transform(np.concatenate(
                (test_data.reshape(test_data.shape[0], -1), pre_mean), 1))
            pre_mean = inversed[:, -pre_mean.shape[1]:]
            inversed = scaler.inverse_transform(np.concatenate(
                (test_data.reshape(test_data.shape[0], -1), pre_std), 1))
            pre_std = inversed[:, -pre_std.shape[1]:]
        #print(pre_std.shape,pre_mean.shape)
        rmse = np.sqrt(mean_squared_error(pre_mean, test_label))
        # get confidence interval by normal distribution
        conf = float(confidence)/100.
        interval_low, interval_up = st.norm.interval(
            conf, loc=pre_mean, scale=pre_std)
        #print(interval_low.shape)
        interval_low = interval_low.reshape(interval_low.shape[0], -1)
        interval_up = interval_up.reshape(interval_up.shape[0], -1)
        k_l = interval_low < test_label
        k_u = interval_up > test_label
        picp = np.mean(k_u * k_l)
        cali_error = np.around(np.abs(picp-conf), decimals=3)
        return interval_low, interval_up, rmse, cali_error

    def evaluation_model_calibration(self, scaler, test_data, test_label):
        """Get predictive intervals and evaluation scores.

        Args:
            scaler: receive the scaler of data loader
            test_data (numpy array): The 3-D input sequence (n_samples,window_size,n_features)
            test_label (numpy array): The 2-D input sequence (n_samples,prediction_window_size)
            t (optional, int):  the forecasting horizon, default to 1
        Returns:
            calibration error (a tuple): the uncertainty evaluation score for test data, i.e. ECPE, EPIW.
        """
        test_data, test_label = Tensor(
            test_data, mstype.float32), Tensor(test_label, mstype.float32)
        # self.rnn_model.set_train(False)
        pre_mean, logvar = self.rnn_model(test_data)
        pre_mean, logvar = pre_mean.asnumpy(), logvar.asnumpy()
        # pre_std = np.sqrt(np.exp(logvar))
        # pre_mean, logvar = pre_mean.reshape(len(pre_mean),1), logvar.reshape(len(logvar),1)
        for _ in range(99):
            pre_mean_temp, sigma_temp = self.rnn_model(test_data)
            pre_mean_temp, sigma_temp = pre_mean_temp.asnumpy(), sigma_temp.asnumpy()
            pre_mean_temp, sigma_temp = pre_mean_temp.reshape(
                len(pre_mean_temp), 1), sigma_temp.reshape(len(sigma_temp), 1)
            pre_mean = np.concatenate((pre_mean, pre_mean_temp), 1)
            logvar = np.concatenate((logvar, sigma_temp), 1)
        # print(pre_mean.shape, logvar.shape, test_label.shape)
        # pre_mean_std = np.std(pre_mean,1).reshape(len(pre_mean),1)
        pre_mean = np.mean(pre_mean, 1).reshape(len(pre_mean), 1)
        logvar = np.mean(logvar, 1).reshape(len(logvar), 1)
        # print(pre_mean.shape, logvar.shape, test_label.shape)
        #sigma = np.log(pre_mean_std) + sigma
        #sigma = np.exp(sigma)
        pre_std = np.sqrt(np.exp(logvar))
        test_data, test_label = test_data.asnumpy(), test_label.asnumpy()
        if scaler:
            inversed = scaler.inverse_transform(np.concatenate(
                (test_data.reshape(test_data.shape[0], -1), test_label), 1))
            test_label = inversed[:, -test_label.shape[1]:]
            inversed = scaler.inverse_transform(np.concatenate(
                (test_data.reshape(test_data.shape[0], -1), pre_mean), 1))
            pre_mean_reverse = inversed[:, -pre_mean.shape[1]:]
            inversed = scaler.inverse_transform(np.concatenate(
                (test_data.reshape(test_data.shape[0], -1), pre_std), 1))
            pre_std_reverse = inversed[:, -pre_std.shape[1]:]

        picps = []
        mpiws = []
        confs = []
        for conf in np.arange(0.05, 1.0, 0.05):
            conf = np.around(conf, decimals=3)
            interval_low, interval_up = st.norm.interval(
                conf, loc=pre_mean_reverse, scale=pre_std_reverse)
            interval_low = interval_low.reshape(interval_low.shape[0], 1)
            interval_up = interval_up.reshape(interval_up.shape[0], 1)

            k_l = interval_low < test_label
            k_u = interval_up > test_label
            picp = np.around(np.mean(k_u * k_l), decimals=4)
            mpiw = np.around(np.mean(interval_up - interval_low), decimals=4)
            confs.append(conf)
            picps.append(picp)
            mpiws.append(mpiw)
        # print(picps, mpiws)
        picp_mean_error = np.around(
            np.mean(np.abs(np.array(picps) - np.array(confs))), decimals=3)
        mpiw_mean_error = np.around(np.mean(np.abs(mpiws)), decimals=3)

        return picp_mean_error, mpiw_mean_error

    def forecast(self, scaler, test_data, confidence=95, is_uncertainty=True):
        """Get predictive intervals and evaluation scores.

        Args:
            scaler: receive the scaler of data loader
            test_data (numpy array): The 3-D input sequence (n_samples,window_size,n_features)
            t (optional, int):  the forecasting horizon, default to 1
            confidence (optional, int): the confidence of predictive intervals.
                Default to 95, output 95% predictive intervals.
            is_uncertainty (optional, bool): whether to get uncertainty,
                if true, outputing PIs, if false, outputing means. Defaults to True.
        Returns:
            PIs (two numpy arrays): the lower bound and the upper bound arrays.
            of the predictive intervals for test data.
        """
        test_data = Tensor(test_data, mstype.float32)
        self.rnn_model.set_train(False)
        pre_mean, logvar = self.rnn_model(test_data)
        pre_mean, logvar = pre_mean.asnumpy(), logvar.asnumpy()
        test_data = test_data.asnumpy()
        pre_std = np.sqrt(np.exp(logvar))
        # recover raw data
        if scaler:
            inversed = scaler.inverse_transform(np.concatenate(
                (test_data.reshape(test_data.shape[0], -1), pre_mean), 1))
            pre_mean = inversed[:, -pre_mean.shape[1]:]
            inversed = scaler.inverse_transform(np.concatenate(
                (test_data.reshape(test_data.shape[0], -1), pre_std), 1))
            pre_std = inversed[:, -pre_std.shape[1]:]
        # get confidence interval by normal distribution
        conf = float(confidence)/100.
        interval_low, interval_up = st.norm.interval(
            conf, loc=pre_mean, scale=pre_std)
        if is_uncertainty:
            return interval_low, interval_up
        return pre_mean
