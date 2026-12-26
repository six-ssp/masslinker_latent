"""NumPy cache IO on ordinary filesystems and mergerfs without mmap support."""
import errno
import os
from pathlib import Path

import numpy as np

_UNSUPPORTED = {errno.ENODEV, errno.ENOSYS, errno.EOPNOTSUPP}


def _owned_backing_file(path):
    """Use mergerfs's own mapping; never change shared mount configuration."""
    actual = Path(os.fsdecode(os.getxattr(path, 'user.mergerfs.fullpath')))
    base = Path(os.fsdecode(os.getxattr(path, 'user.mergerfs.basepath')))
    if not actual.is_absolute() or not base.is_absolute() or not actual.is_relative_to(base):
        raise OSError('Invalid mergerfs backing-file mapping')
    if not actual.resolve(strict=True).is_relative_to(base.resolve(strict=True)):
        raise OSError('Backing file escapes its filesystem branch')
    source, target = Path(path).stat(), actual.stat()
    if source.st_uid != os.getuid() or target.st_uid != source.st_uid:
        raise OSError('Backing file must belong to the current user')
    if source.st_size != target.st_size or source.st_mtime_ns != target.st_mtime_ns:
        raise OSError('Backing-file metadata differs from the logical file')
    return actual


def load_array(path, mmap_mode='r'):
    try:
        return np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
    except OSError as exc:
        if mmap_mode is None or exc.errno not in _UNSUPPORTED:
            raise
        try:
            backing = _owned_backing_file(path)
        except OSError:
            # A non-mergerfs filesystem may permit ordinary reads only.
            return np.load(path, allow_pickle=False)
        return np.load(backing, mmap_mode=mmap_mode, allow_pickle=False)


def open_memmap_array(path, **kwargs):
    try:
        return np.lib.format.open_memmap(path, **kwargs)
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED:
            raise
        # NumPy has already created the header and sized this owned file.
        # Map that very file through the filesystem-provided backing path.
        return np.lib.format.open_memmap(_owned_backing_file(path), **kwargs)
