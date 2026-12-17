"""Leaf-only VQAv2 bindings. Never put an external input link in the run workspace.

The only native dataset readers on this profile are Question_type.open,
vqa_data_memory.open and vqa_data_memory.h5py.File. Interpose on these two
modules at their *original* import boundary (native autocast/RNG bindings intact).
Do not monkeypatch builtins, h5py globally, or any scoring/training operation.
"""
from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def identity(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


class DatasetReaders:
    def __init__(self, native, inventory):
        self.native = native
        self.entries = {native/k: v for k,v in inventory.items() if k.startswith('datasets/')}
        self.modules = {'Question_type':native/'Question_type.py', 'vqa_data_memory':native/'VL-T5/src/vqa_data_memory.py'}
        if len(self.entries) != 41 or any(n in sys.modules for n in self.modules):
            raise RuntimeError('Unexpected native VQAv2 data reader bootstrap')
        sys.meta_path.insert(0,self)

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.modules:
            return None
        spec = PathFinder.find_spec(fullname,path)
        if not spec or Path(spec.origin) != self.modules[fullname]:
            raise ImportError('Unpinned native data reader: '+fullname)
        original = spec.loader
        def exec_module(mod):
            mod.open = self.text
            original.exec_module(mod)
            if fullname == 'vqa_data_memory':
                mod.h5py = SimpleNamespace(File=self.hdf5)
        spec.loader = SimpleNamespace(create_module=lambda spec: None, exec_module=exec_module)
        return spec

    def descriptor(self, logical, suffix):
        key = Path(os.path.abspath(logical))
        if key not in self.entries or key.suffix != suffix:
            raise PermissionError('Native reader requested an uncertified input: '+str(key))
        entry = self.entries[key]
        fd = os.open(entry['path'],os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        if identity(os.fstat(fd)) != entry['stat']:
            os.close(fd)
            raise RuntimeError('Input identity changed after content verification: '+str(key))
        return fd

    def text(self, path, mode='r'):
        if mode != 'r':
            raise PermissionError('Native dataset JSON must be opened read-only')
        return os.fdopen(self.descriptor(path,'.json'), 'r')

    def hdf5(self, path, mode):
        import h5py
        if mode != 'r':
            raise PermissionError('Native feature HDF5 must be opened read-only')
        fd = self.descriptor(path,'.h5')
        try:
            # Reopen the verified inode, not a replaceable pathname. h5py owns the
            # second read-only descriptor, exactly as in the original native loader.
            return h5py.File(f'/proc/self/fd/{fd}', 'r')
        finally:
            os.close(fd)
