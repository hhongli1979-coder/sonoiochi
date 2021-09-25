# Copyright 2021 Huawei Technologies Co., Ltd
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
from .base_options import BaseOptions


class TestOptions(BaseOptions):
    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        parser.add_argument('--ntest',
                            type=int,
                            default=float("inf"),
                            help='# of test examples.')
        parser.add_argument('--results_dir',
                            type=str,
                            default='./results/',
                            help='saves results here.')
        parser.add_argument('--aspect_ratio',
                            type=float,
                            default=1.0,
                            help='aspect ratio of result images')
        parser.add_argument('--phase',
                            type=str,
                            default='test',
                            help='train, val, test, etc')
        parser.add_argument(
            '--which_epoch',
            type=str,
            default='latest',
            help='which epoch to load? set to latest to use latest cached model'
        )
        parser.add_argument('--how_many',
                            type=int,
                            default=70,
                            help='how many test images to run')
        parser.add_argument('--save2',
                            action='store_true',
                            help='only save real_A and fake_B')

        # To avoid cropping, the loadSize should be the same as fineSize
        parser.set_defaults(loadSize=parser.get_default('fineSize'))
        self.isTrain = False
        return parser
