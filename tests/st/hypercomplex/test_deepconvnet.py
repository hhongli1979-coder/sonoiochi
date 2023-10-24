import json
import base64
import argparse
import datetime
import os
import stat
import numpy as np
import mindspore.hypercomplex
from mindspore import Tensor, context, nn, ops
from deepconvnet import DeepConvNet
from data import prepare_musicnet
from sklearn.metrics import average_precision_score


def train(model, dataset, loss_fn, optimizer):
    # Define construct function
    def construct_fn(data, label):
        logits = model(data)
        out = ops.reshape(logits, (-1,))
        gt = ops.reshape(label, (-1,))
        loss = loss_fn(out, gt)
        return loss, out

    # Get gradient function
    grad_fn = ops.value_and_grad(construct_fn, None, optimizer.parameters, has_aux=True)

    # Define function of one-step training
    def train_step(data, label):
        (loss, _), grads = grad_fn(data, label)
        loss = ops.depend(loss, optimizer(grads))
        return loss

    train_loss = 0.
    size = len(dataset)
    model.set_train()
    for batch, (x, y) in enumerate(dataset):
        label = mindspore.Tensor(y.numpy(), dtype=mindspore.float32)
        inputs = x.numpy()
        inputs = np.expand_dims(inputs, axis=-2)
        if len(inputs.shape) == 4:
            inputs = np.transpose(inputs, (1, 0, 2, 3))
        data = mindspore.Tensor(inputs)
        loss = train_step(data, label)
        train_loss += loss.asnumpy()
        if batch % 100 == 0:
            loss, current = loss.asnumpy(), batch
            print(f"loss: {loss:>7f}  [{current:>3d}/{size:>3d}]")
    train_loss /= size
    print(f"Train: \n Avg loss: {train_loss:>8f} \n")
    return train_loss


def test(model, dataset, loss_fn):
    num_batches = len(dataset)
    model.set_train(False)
    test_loss = 0.
    y_true = np.array([], dtype=np.float32)
    y_pred = np.array([], dtype=np.float32)
    for x, y in dataset:
        label = mindspore.Tensor(y.numpy(), dtype=mindspore.float32)
        inputs = x.numpy()
        inputs = np.expand_dims(inputs, axis=-2)
        if len(inputs.shape) == 4:
            inputs = np.transpose(inputs, (1, 0, 2, 3))
        data = mindspore.Tensor(inputs)
        pred = model(data)
        pred = ops.reshape(pred, (-1,))
        targets = ops.reshape(label, (-1,))
        test_loss += loss_fn(pred, targets).asnumpy()
        y_true = np.concatenate((y_true, targets.asnumpy()), axis=0)
        y_pred = np.concatenate((y_pred, pred.asnumpy()), axis=0)
    test_loss /= num_batches
    test_avgp = average_precision_score(y_true, y_pred)
    print(f"Test: \n Avgp: {(100. * test_avgp):>0.2f}%, Avg loss: {test_loss:>8f} \n")
    return test_avgp, test_loss


def cell_to_json(cell: nn.Cell) -> dict:
    obj = {}
    for p in cell.trainable_params() + cell.untrainable_params():
        data = p.asnumpy()
        bin_ = data.tobytes()
        s = base64.b64encode(bin_).decode('ascii')
        shape = list(data.shape)
        obj[p.name] = {
            'data': s,
            'shape': shape,
            'dtype': data.dtype.name
        }
    return obj


def json_to_cell(cell: nn.Cell, json_data: dict) -> None:
    for name in json_data:
        data = json_data[name]
        bytes_ = base64.b64decode(data['data'].encode('ascii'))
        shape = data['shape']
        dt = np.dtype(data['dtype'])
        t = np.frombuffer(bytes_, dtype=dt)
        t = np.reshape(t, shape)
        param = cell.parameters_dict()[name]
        update = nn.ParameterUpdate(param)
        update.phase = 'update_param'
        update(Tensor(t))


def save_checkpoint(net: nn.Cell,
                    optim: nn.Cell,
                    epoch: int,
                    test_avgp: [float],
                    test_loss: [float],
                    train_loss: [float],
                    path: str) -> None:
    json_data = {
        'epoch': epoch,
        'test_avgp': test_avgp,
        'test_loss': test_loss,
        'train_loss': train_loss,
        'model': cell_to_json(net),
        'optim': cell_to_json(optim)
    }
    json_str = json.dumps(json_data)
    flags = os.O_WRONLY | os.O_CREAT
    modes = stat.S_IWUSR | stat.S_IRUSR
    with os.fdopen(os.open(path, flags, modes), 'w') as f:
        f.write(json_str)


def load_checkpoint(net: nn.Cell,
                    optim: nn.Cell,
                    test_avgp: [],
                    test_loss: [],
                    train_loss: [],
                    path: str) -> int:
    flags = os.O_RDONLY
    modes = stat.S_IWUSR | stat.S_IRUSR
    with os.fdopen(os.open(path, flags, modes), 'r') as f:
        json_str = f.readline()
    json_data = json.loads(json_str)
    epoch = json_data['epoch']
    test_avgp.extend(json_data['test_avgp'])
    test_loss.extend(json_data['test_loss'])
    train_loss.extend(json_data['train_loss'])
    model_data = json_data['model']
    optim_data = json_data['optim']
    json_to_cell(net, model_data)
    json_to_cell(optim, optim_data)
    return epoch


def get_lr_schedule(epoch_max: int, train_dataset_size: int) -> [float]:
    lr_schedule = nn.cosine_decay_lr(1e-6, 2e-1, epoch_max, 1, epoch_max)
    lr_schedule = [val for val in lr_schedule for _ in range(train_dataset_size)]
    return lr_schedule


def save_history(hist: [float], path: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT
    modes = stat.S_IWUSR | stat.S_IRUSR
    with os.fdopen(os.open(path, flags, modes), 'w') as f:
        for ep, item in enumerate(hist):
            f.write(f'{ep}) {item}\n')


def main() -> None:
    default_train_iterations = 1000
    default_batch_size = 64
    default_max_epochs = 30
    default_seed = 0
    op_modules = {
        'real': mindspore.nn,
        'dual': mindspore.hypercomplex.dual,
        'complex': mindspore.hypercomplex.complex,
        'double': mindspore.hypercomplex.double,
    }

    parser = argparse.ArgumentParser(description='MindSpore ResNet Testing')
    parser.add_argument(
        '--dataset', default=None, type=str, metavar='DS', required=True,
        help='Path to the MusicNet dataset'
    )
    parser.add_argument(
        '--bs', default=default_batch_size, type=int, metavar='N', required=False,
        help=f'Mini-batch size of validation set. Default: {default_batch_size}'
    )
    parser.add_argument(
        '--epoch_max', default=default_max_epochs, type=int, metavar='E', required=False,
        help=f'Max number of epochs. Default: {default_max_epochs}'
    )
    parser.add_argument(
        '--resume', default=None, type=str, metavar='R', required=False,
        help='Path to the checkpoint for resuming. Default: None'
    )
    parser.add_argument(
        '--seed', default=default_seed, type=int, metavar='S', required=False,
        help=f'Seed for the randomizer. Default: {default_seed}'
    )
    parser.add_argument(
        '--algebra', default=None, type=str, metavar='ALG', required=True,
        help="Algebra of the model. Must be one of: 'real', 'dual', 'complex', or 'double'"
    )
    parser.add_argument(
        '--iter', default=default_train_iterations, type=int, metavar='IT', required=False,
        help=f'Train iteration count per epoch. Default: {default_train_iterations}'
    )
    args = parser.parse_args()

    mindspore.set_seed(args.seed)
    np.random.seed(args.seed)

    op_module = op_modules.get(args.algebra)
    if op_module is None:
        raise ValueError('Only real, dual, complex and double number domains are supported, '
                         f'but got: algebra={args.algebra}')

    print(f'Building {args.algebra} model')
    net = DeepConvNet(ops=op_module)

    print(f'Preparing the dataset')
    train_dataset, test_dataset = prepare_musicnet(args.dataset, args.iter, args.bs, args.algebra != 'real')

    lr_schedule = get_lr_schedule(args.epoch_max, len(train_dataset))
    criterion = nn.BCELoss(reduction='mean')
    optim = nn.SGD(
        net.trainable_params(),
        learning_rate=lr_schedule,
        momentum=0.1,
        weight_decay=1e-4
    )

    epoch_start = 0
    best_avgp = 0.
    test_avgp, test_loss, train_loss = [], [], []
    if args.resume is not None:
        print(f'Loading checkpoint: {args.resume}')
        epoch_start = load_checkpoint(net, optim, test_avgp, test_loss, train_loss, args.resume)
        best_avgp = max(test_avgp)

    for x, y in test_dataset:
        print(f"Shape of input [N, C, H, W]: {x.shape} {x.dtype}")
        print(f"Shape of label: {y.shape} {y.dtype}")
        break

    name = f"musicnet_{args.algebra}_seed{args.seed}"
    print(f'name = {name}')
    print(f'epochs = {epoch_start + 1} - {args.epoch_max}')
    start = datetime.datetime.now()
    for t in range(epoch_start, args.epoch_max):
        if (t - epoch_start) % 10 == 1:
            elapsed = datetime.datetime.now() - start
            estimated = start + elapsed * (args.epoch_max - epoch_start) / (t - epoch_start)
            print(f'\nETA: {estimated:%Y-%m-%d %H:%M:%S}')
        print(f"Epoch {t + 1}\n------------------------------- {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
        loss = train(net, train_dataset, criterion, optim)
        train_loss.append(loss)
        avgp, loss = test(net, test_dataset, criterion)
        test_avgp.append(avgp)
        test_loss.append(loss)

        save_checkpoint(
            net, optim, t + 1, test_avgp, test_loss, train_loss, f'./results/checkpoints/checkpoint_{name}.ckpt'
        )
        if avgp > best_avgp:
            print(f'Best avgp is now {avgp}')
            best_avgp = avgp
            save_checkpoint(
                net, optim, t + 1, test_avgp, test_loss, train_loss, f'./results/checkpoints/best_model_{name}.ckpt'
            )

        save_history(train_loss, f'./results/train_loss/train_loss_{name}.txt')
        save_history(test_avgp, f'./results/test_avgp/test_avgp_{name}.txt')
        save_history(test_loss, f'./results/test_loss/test_loss_{name}.txt')
    print("Done!")


if __name__ == '__main__':
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU", device_id=0)
    main()
