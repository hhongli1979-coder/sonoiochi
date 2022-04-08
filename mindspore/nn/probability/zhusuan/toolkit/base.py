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
""" Base model """
import abc
__all__=['BaseModel']
class BaseModel(metaclass=abc.ABCMeta):
    """ The base model top class """
    @abc.abstractmethod
    def __init__(self, contamination=0.1):
        if not 0. < contamination <= 0.5:
            raise ValueError("contamination must be in (0, 0.5], "
                             "got: %f" % contamination)

        self.contamination = contamination

    @abc.abstractmethod
    def fit(self, x, y=None):
        pass

    def forecast(self, x, t):
        """Forecast the input.

        Args:
            X (array_like): The input sequence of shape (n_length, n_features) or (n_length,).
            t (int): time index of to-be-forecast samples.

        Returns:
            X_1 (ndarray): Forecast samples of shape (n_length, n_features)
        """

    def save(self, path):
        """Save the model to path

        Args:
            path (string): model save path
        """

    def load(self, path):
        """Load the model from path

        Args:
            path (string): model load path
        """
