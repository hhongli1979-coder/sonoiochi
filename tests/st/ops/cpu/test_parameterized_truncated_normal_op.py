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
import numpy as np
import pytest
import mindspore.context as context
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore import Tensor
from mindspore.ops import operations as P
from numpy import inf

#context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

class NetParameterizedTruncatedNormal(nn.Cell):
    def __init__(self):
        super(NetParameterizedTruncatedNormal, self).__init__()
        self.parameterizedtruncatednormal = P.ParameterizedTruncatedNormal()

    def construct(self, shape, mean, stdevs, min, max):
        return self.parameterizedtruncatednormal(shape, mean, stdevs, min, max)

def test_parameterizedtruncatednormal():
    shape = Tensor([2, 2])
    mean = Tensor([0.0])
    stdevs = Tensor([1.0])
    min = Tensor([float(-inf)])
    max = Tensor([float(inf)])

    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    parameterizedtruncatednormal = NetParameterizedTruncatedNormal()
    output = parameterizedtruncatednormal(shape, mean, stdevs, min, max)
    print(output)

    def construct(self, x, w):
        return self.parameterizedtruncatednormal(x, w)

