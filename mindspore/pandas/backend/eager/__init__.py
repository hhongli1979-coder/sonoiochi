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


from .eager_frame import *
from .eager_io import *
from .eager_general import *
from .partition import *
from .partition_operators import *

import mindspore.pandas as mpd
if mpd.config.concurrency == 'ray':
    from .ray.ray_scheduler import RayScheduler as Scheduler
    import atexit
    Scheduler.init()
    atexit.register(Scheduler.shutdown)
elif mpd.config.concurrency == 'plasma':
    from .plasma.plasma_scheduler import PlasmaScheduler as Scheduler
    import atexit
    Scheduler.init()
    atexit.register(Scheduler.shutdown)
elif mpd.config.concurrency == 'multiprocess':
    from .datasystem.scheduler import Scheduler
    import atexit
    Scheduler.init()
    atexit.register(Scheduler.shutdown)
elif mpd.config.concurrency == 'yr':
    from .yuanrong.yr_scheduler import YrScheduler as Scheduler
    import atexit
    Scheduler.init()
    atexit.register(Scheduler.shutdown)
