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
"""hub config."""
parser = argparse.ArgumentParser(description="FasterRcnn")
parser.add_argument("--backbone", type=str, default="resnet_v1.5_50", help="backbone, default is resnet_v1.5_50")
args_opt = parser.parse_args()
if args_opt.backbone == "resnet_v1.5_50":
    from src.config import config
    from src.FasterRcnn.faster_rcnn_r50 import Faster_Rcnn_Resnet50
    net = Faster_Rcnn_Resnet50(config)
elif args_opt.backbone == 'inception_resnet_v2':
    from src.config_InceptionResnetV2 import config
    from src.FasterRcnn.faster_rcnn_inceptionresnetv2 import Faster_Rcnn_InceptionResnetV2
    net = Faster_Rcnn_InceptionResnetV2(config)

def create_network(name, *args, **kwargs):
    if name == "faster_rcnn":
        return net
    raise NotImplementedError(f"{name} is not implemented in the repo")
