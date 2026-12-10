"""Convert synchronization.py's trajectories.pt into phases_grid025.npz, without torch.

``synchronization.py`` saves the phase trajectories with ``torch.save`` (a zip
holding a pickle plus raw tensor storages). This module reads such a file with
numpy only. Its unpickler accepts nothing but the tensor-rebuild function,
the storage types and OrderedDict, and raises on anything else.

Usage, from ``benchmark/kuramoto_gnn``::

    python blog_figures/pt_numpy.py \
        results/sherlock_D/results/synchronization_grid025/trajectories.pt \
        results/sherlock_D/results/synchronization_grid025/phases_grid025.npz

The npz keeps the arrays the blog's Figure 8 plots, with unchanged values:
``learned`` and ``zero`` (float32, [times, nodes]: one channel per model),
``learned_channel`` and ``zero_channel`` (the channel indices),
``y`` (int64 class labels) and ``time`` (float64 grid).
"""
import collections
import io
import pickle
import zipfile

import numpy as np

_DTYPES = {
    'FloatStorage': np.float32, 'DoubleStorage': np.float64,
    'HalfStorage': np.float16, 'LongStorage': np.int64,
    'IntStorage': np.int32, 'ShortStorage': np.int16,
    'CharStorage': np.int8, 'ByteStorage': np.uint8, 'BoolStorage': np.bool_,
}


class _Storage:
    def __init__(self, name):
        self.dtype = _DTYPES[name]
        self.data = None


def _rebuild_tensor_v2(storage, offset, size, stride, *args, **kwargs):
    item = np.dtype(storage.dtype).itemsize
    return np.lib.stride_tricks.as_strided(
        storage.data[offset:], shape=tuple(size),
        strides=tuple(s * item for s in stride)).copy()


def load(path):
    """Return the object saved by torch.save, with tensors as numpy arrays."""
    with zipfile.ZipFile(path) as zf:
        prefix = zf.namelist()[0].split('/')[0]

        class Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == 'torch._utils' and name == '_rebuild_tensor_v2':
                    return _rebuild_tensor_v2
                if module == 'torch' and name in _DTYPES:
                    return name
                if module == 'collections' and name == 'OrderedDict':
                    return collections.OrderedDict
                raise pickle.UnpicklingError(f'unexpected {module}.{name}')

            def persistent_load(self, pid):
                _, storage_type, key, _location, numel = pid
                storage = _Storage(storage_type)
                storage.data = np.frombuffer(zf.read(f'{prefix}/data/{key}'),
                                             dtype=storage.dtype, count=numel)
                return storage

        return Unpickler(io.BytesIO(zf.read(f'{prefix}/data.pkl'))).load()


def convert(src, dst):
    saved = load(src)
    traj = saved['trajectories']
    np.savez_compressed(
        dst,
        learned=traj['learned']['phases'], zero=traj['zero']['phases'],
        learned_channel=np.int64(traj['learned']['channel']),
        zero_channel=np.int64(traj['zero']['channel']),
        y=np.asarray(saved['y'], dtype=np.int64),
        time=np.asarray(saved['time'], dtype=np.float64))
    check = np.load(dst, allow_pickle=False)
    for name in ('learned', 'zero'):
        assert np.array_equal(check[name], traj[name]['phases']), name
    assert np.array_equal(check['y'], saved['y'])


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('src', help='trajectories.pt written by synchronization.py')
    parser.add_argument('dst', help='output .npz')
    args = parser.parse_args()
    convert(args.src, args.dst)
    print('wrote', args.dst)
