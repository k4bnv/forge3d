"""The single kaolin function FlexiCubes needs."""


def check_tensor(tensor, shape=None, dtype=None, device=None, throw=True):
    ok = shape is None or (tensor.ndim == len(shape) and
                           all(s is None or s == t for s, t in zip(shape, tensor.shape)))
    ok = ok and (dtype is None or tensor.dtype == dtype) and (device is None or tensor.device.type == device)
    if not ok and throw:
        raise ValueError(f"unexpected tensor {tuple(tensor.shape)} {tensor.dtype}, wanted {shape}")
    return ok
