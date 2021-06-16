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
# ===========================================================================

"""
    Evaluate Pix2Pix Model.
"""

from mindspore import Tensor, nn
from mindspore.train.serialization import load_checkpoint
from mindspore.train.serialization import load_param_into_net
from src.dataset.pix2pix_dataset import pix2pixDataset_val, create_val_dataset
from src.models.pix2pix import Pix2Pix, get_generator, get_discriminator
from src.models.loss import D_Loss, D_WithLossCell, G_Loss, G_WithLossCell, TrainOneStepCell
from src.utils.tools import save_image, get_lr
from src.utils.config import get_args

if __name__ == '__main__':

    args = get_args()

    # 数据
    # dataset = pix2pixDataset(root_dir=args.train_data_dir)
    dataset_val = pix2pixDataset_val(root_dir=args.val_data_dir)
    # ds = create_train_dataset(dataset)
    ds_val = create_val_dataset(dataset_val)
    print("ds:", ds_val.get_dataset_size())
    print("ds:", ds_val.get_col_names())
    print("ds.shape:", ds_val.output_shapes())
    # print("ds.dtype:", ds)
    steps_per_epoch = ds_val.get_dataset_size()

    netG = get_generator()
    netD = get_discriminator()

    pix2pix = Pix2Pix(generator=netG, discriminator=netD)

    d_loss_fn = D_Loss()
    g_loss_fn = G_Loss()
    d_loss_net = D_WithLossCell(backbone=pix2pix, loss_fn=d_loss_fn)
    g_loss_net = G_WithLossCell(backbone=pix2pix, loss_fn=g_loss_fn)

    d_opt = nn.Adam(pix2pix.netD.trainable_params(), learning_rate=get_lr(), beta1=0.5, beta2=0.999, loss_scale=1)
    g_opt = nn.Adam(pix2pix.netG.trainable_params(), learning_rate=get_lr(), beta1=0.5, beta2=0.999, loss_scale=1)

    train_net = TrainOneStepCell(loss_netD=d_loss_net, loss_netG=g_loss_net, optimizerD=d_opt, optimizerG=g_opt, sens=1)
    train_net.set_train()

    # training loop
    G_losses = []
    D_losses = []

    ckpt_url = args.ckpt
    print("CKPT:", ckpt_url)
    param_G = load_checkpoint(ckpt_url)
    load_param_into_net(netG, param_G)

    # data_loader = ds.create_dict_iterator(output_numpy=True, num_epochs=args.epoch_num)
    data_loader_val = ds_val.create_dict_iterator(output_numpy=True, num_epochs=args.epoch_num)
    print("Starting Predicting Loop...")
    # for epoch in range(1):
    for i, data in enumerate(data_loader_val):
        input_image = Tensor(data["input_images"])
        target_image = Tensor(data["target_images"])
        # 打印处理后的图片
        # save_image(input_image, './input_image/' + str(i))
        # save_image(target_image, './target_image/' + str(i))
        # print("处理后的图片已保存")
        fake_image = netG(input_image)
        save_image(fake_image, args.predict_dir + str(i + 1))
        print("=======image", i + 1, "saved success=======")
