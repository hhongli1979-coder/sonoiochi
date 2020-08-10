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
"""Toolbox for Uncertainty Evaluation."""
import numpy as np

import mindspore.common.dtype as mstype
from mindspore._checkparam import check_int_postive
from mindspore.common.tensor import Tensor
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.train import Model
from mindspore.train.callback import LossMonitor
from ...cell import Cell
from ...layer.basic import Dense, Flatten, Dropout
from ...layer.container import SequentialCell
from ...loss import SoftmaxCrossEntropyWithLogits, MSELoss
from ...metrics import Accuracy, MSE
from ...optim import Adam


class UncertaintyEvaluate:
    r"""
    Toolbox for Uncertainty Evaluation.

    Args:
        task (str): Option for the task types of network. Default: None.
            - regression: A regression network, the output size of each sample is 1.
            - classification: A classification network, the output size of each sample is same as the number of labels.
        kind (str): Option for the uncertainty types. Default: None.
            - epistemic: Evaluate the epistemic uncertainty.
            - aleatoric: Evaluate the aleatoric uncertainty.
        model (Cell): The network to evaluate. Default: None.
        train_dataset (Dataset): A dataset iterator. Default: None.
        num_classes (int): The number of labels of classification.
                      If the task type is classification, it must be set; if not classification, it need not to be set.
                      Default: None.
        epochs (int): Total number of iterations on the data. Default: 1.
    """

    def __init__(self, task=None, kind=None, model=None, train_dataset=None, num_classes=None, epochs=1):
        self.task = task
        self.kind = kind
        self.model = model
        self.train_dataset = train_dataset
        self.labels = check_int_postive(num_classes)
        self.epochs = epochs
        self._check_arg()
        self.concat = P.Concat(axis=0)
        self.sum = P.ReduceSum()
        self.pow = P.Pow()

    def _check_arg(self):
        if self.task not in ('regression', 'classification'):
            raise ValueError('The task should be regression or classification.')
        if self.kind not in ('epistemic', 'aleatoric'):
            raise ValueError('The kind should be epistemic or aleatoric.')
        if self.task == 'classification':
            if self.labels is None:
                raise ValueError("Classification task needs to input labels.")

    def _normalize(self, data):
        area = np.max(data) - np.min(data)
        return (data - np.min(data)) / area

    def _epistemic_train(self):
<<<<<<< HEAD
        """
        Train the model of epistemic.
        """
=======
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
        epi_network = EpistemicModel(self.model)
        if epi_network.drop_count == 0:
            if self.task == 'classification':
                net_loss = SoftmaxCrossEntropyWithLogits(is_grad=False, sparse=True, reduction="mean")
                net_opt = Adam(epi_network.trainable_params())
                model = Model(epi_network, net_loss, net_opt, metrics={"Accuracy": Accuracy()})
            else:
                net_loss = MSELoss()
                net_opt = Adam(epi_network.trainable_params())
                model = Model(epi_network, net_loss, net_opt, metrics={"MSE": MSE()})
            model.train(self.epochs, self.train_dataset, callbacks=[LossMonitor()])
<<<<<<< HEAD
        return epi_network

    def _classification_epistemic_eval(self, test_dataset, mc=10):
        """
        Eval the classification model of epistemic.
        """
=======
            return model._network
        else:
            return epi_network

    def _classification_epistemic_eval(self, test_dataset, mc=10):
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
        network = self._epistemic_train()
        network.set_train(True)
        epi_uncertainty = []
        for data in test_dataset.create_dict_iterator():
            data = Tensor(data['image'], mstype.float32)
            outputs = [None] * mc
            for i in range(mc):
                pred = network(data)
                outputs[i] = pred.asnumpy()
            outputs = np.stack(outputs, axis=2)
            var = outputs.var(axis=2)
            epi_uncertainty.append(var)
        epi_uncertainty = self._normalize(np.array(epi_uncertainty))
        return epi_uncertainty

    def _regression_epistemic_eval(self, test_dataset, mc=10):
<<<<<<< HEAD
        """
        Eval the regression model of epistemic.
        """
=======
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
        network = self._epistemic_train()
        network.set_train(True)
        epi_uncertainty = []
        for data in test_dataset.create_dict_iterator():
            data = Tensor(data['image'], mstype.float32)
            outputs = [None] * mc
            for i in range(mc):
                pred = network(data)
                outputs[i] = pred.asnumpy()
            outputs = np.stack(outputs, axis=1)
            var = outputs.var(axis=1)
            var = [item[0] for item in var]
            epi_uncertainty.append(var)
        epi_uncertainty = self._normalize(np.array(epi_uncertainty))
        return epi_uncertainty

    def _aleatoric_train(self):
<<<<<<< HEAD
        """
        Train the model of aleatoric.
        """
=======
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
        if self.task == 'classification':
            ale_network = AleatoricClassificationModel(self.model, self.labels)
            net_loss = aleatoric_classification_loss()
            net_opt = Adam(ale_network.trainable_params())
            model = Model(ale_network, net_loss, net_opt, metrics={"Accuracy": Accuracy()})
        else:
            ale_network = AleatoricRegressionModel(self.model, self.labels)
            net_loss = aleatoric_regression_loss()
            net_opt = Adam(ale_network.trainable_params())
            model = Model(ale_network, net_loss, net_opt, metrics={"MSE": MSE()})
        model.train(self.epochs, self.train_dataset, callbacks=[LossMonitor()])
<<<<<<< HEAD
        return ale_network

    def _classification_aleatoric_eval(self, test_dataset):
        """
        Eval the classification model of aleatoric.
        """
=======
        return model._network

    def _classification_aleatoric_eval(self, test_dataset):
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
        network = self._aleatoric_train()
        ale_uncertainty = []
        for data in test_dataset.create_dict_iterator():
            data = Tensor(data['image'], mstype.float32)
            pred, var = network(data)
            ale = self.sum(self.pow(var, 2), 1)
            ale_uncertainty.append(ale.asnumpy())
        ale_uncertainty = self._normalize(np.array(ale_uncertainty))
        return ale_uncertainty

    def _regression_aleatoric_eval(self, test_dataset):
<<<<<<< HEAD
        """
        Eval the regression model of aleatoric.
        """
=======
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
        network = self._aleatoric_train()
        ale_uncertainty = []
        for data in test_dataset.create_dict_iterator():
            data = Tensor(data['image'], mstype.float32)
<<<<<<< HEAD
            _, var = network(data)
=======
            pred, var = network(data)
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
            ale = self.sum(self.pow(var, 2), 1)
            ale_uncertainty.append(ale.asnumpy())
        ale_uncertainty = self._normalize(np.array(ale_uncertainty))
        return ale_uncertainty

    def eval(self, test_dataset=None):
        """
        evaluate the uncertainty of test_dataset.

        Args:
            test_dataset (Dataset): A dataset iterator.

        Returns:
            numpy.dtype, the aleatoric or epistemic uncertainty.
        """
        if test_dataset is None:
            raise ValueError('The test_dataset should not be empty or None')
        if self.kind == 'epistemic' and self.task == 'classification':
            epi_uncertainty = self._classification_epistemic_eval(test_dataset)
            return epi_uncertainty
        if self.kind == 'epistemic' and self.task == 'regression':
            epi_uncertainty = self._regression_epistemic_eval(test_dataset)
            return epi_uncertainty
        if self.kind == 'aleatoric' and self.task == 'classification':
            ale_uncertainty = self._classification_aleatoric_eval(test_dataset)
            return ale_uncertainty
        if self.kind == 'aleatoric' and self.task == 'regression':
            ale_uncertainty = self._regression_aleatoric_eval(test_dataset)
            return ale_uncertainty
<<<<<<< HEAD
        return


class EpistemicModel(Cell):
    """
    The epistemic model.
    """
    def __init__(self, model):
        super(EpistemicModel, self).__init__()
        self.model = self._make_epistemic(model)
        self.cells = model._cells
=======


class EpistemicModel(Cell):
    def __init__(self, model):
        super(EpistemicModel, self).__init__()
        self.model = self._make_epistemic(model)
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
        self.drop_count = 0

    def construct(self, x):
        x = self.model(x)
        return x

    def _make_epistemic(self, model):
<<<<<<< HEAD
        for (name, layer) in self.cells.items():
=======
        for (name, layer) in model._cells.items():
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
            if isinstance(layer, Dropout):
                self.drop_count += 1
                return model
        for (name, layer) in model._cells.items():
            if isinstance(layer, Dense):
                uncertainty_layer = layer
                uncertainty_name = name
                drop = Dropout(keep_prob=0.5)
                bnn_drop = SequentialCell([uncertainty_layer, drop])
                setattr(model, uncertainty_name, bnn_drop)
                return model
        raise ValueError("the model has not Dense Layer or Convolution Layer, "
                         "it can not evaluate epistemic uncertainty so far.")


class AleatoricClassificationModel(Cell):
<<<<<<< HEAD
    """
    The aleatoric classification model.
    """
=======
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
    def __init__(self, model, labels):
        super(AleatoricClassificationModel, self).__init__()
        self.model = model
        self.var_layer = Dense(labels, labels)

    def construct(self, x):
        pred = self.model(x)
        var = self.var_layer(pred)
        return pred, var


class AleatoricRegressionModel(Cell):
<<<<<<< HEAD
    """
    The aleatoric regression model.
    """
    def __init__(self, model, labels):
        super(AleatoricRegressionModel, self).__init__()
        self.model, self.var_layer, self.pred_layer = self._make_aleatoric(model)
        self.cells = model._cells
=======
    def __init__(self, model, labels):
        super(AleatoricRegressionModel, self).__init__()
        self.model, self.var_layer, self.pred_layer = self._make_aleatoric(model)
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3

    def construct(self, x):
        x = self.model(x)
        pred = self.pred_layer(x)
        var = self.var_layer(x)
        return pred, var

    def _make_aleatoric(self, model):
        dense_layer = dense_name = None
<<<<<<< HEAD
        for (name, layer) in self.cells.items():
=======
        for (name, layer) in model._cells.items():
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
            if isinstance(layer, Dense):
                dense_layer = layer
                dense_name = name
        if dense_layer is None:
            raise ValueError("the model has not Dense Layer, "
                             "it can not evaluate aleatoric uncertainty so far.")
        setattr(model, dense_name, Flatten())
        var_layer = Dense(dense_layer.in_channels, dense_layer.out_channels)
        return model, var_layer, dense_layer


class aleatoric_regression_loss(Cell):
<<<<<<< HEAD
    """
    The loss function of aleatoric regression model.
    """
=======
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
    def __init__(self):
        super(aleatoric_regression_loss, self).__init__()
        self.mean = P.ReduceMean()
        self.exp = P.Exp()
        self.pow = P.Pow()

    def construct(self, label_pred, y):
        y_pred, var = label_pred
        loss = self.mean(0.5 * (self.exp(-var)) * self.pow((y - y_pred), 2) + 0.5 * var)
        return loss


class aleatoric_classification_loss(Cell):
<<<<<<< HEAD
    """
    The loss function of aleatoric classification model.
    """
=======
>>>>>>> bff7720c8d79afcb2f2332d454db3ea7cee5deb3
    def __init__(self):
        super(aleatoric_classification_loss, self).__init__()
        self.sum = P.ReduceSum()
        self.exp = P.Exp()
        self.normal = C.normal
        self.to_tensor = P.ScalarToArray()
        self.entropy = SoftmaxCrossEntropyWithLogits(is_grad=False, sparse=True, reduction="mean")

    def construct(self, label_pred, y):
        y_pred, var = label_pred
        sample_times = 10
        epsilon = self.normal((1, sample_times), self.to_tensor(0.0), self.to_tensor(1.0), 0)
        total_loss = 0
        for i in range(sample_times):
            y_pred_i = y_pred + epsilon[0][i] * var
            loss = self.entropy(y_pred_i, y)
            total_loss += loss
        avg_loss = total_loss / sample_times
        return avg_loss
