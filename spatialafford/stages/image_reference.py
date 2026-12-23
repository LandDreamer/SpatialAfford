"""Reference immutable input images without copying their pixels."""

import os, shutil
from pathlib import Path


def reference(src, dst, overwrite=False):
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        return False
    if dst.exists() and not overwrite:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary = dst.with_name(dst.name + f".{os.getpid()}.reference")
    try:
        temporary.symlink_to(src.resolve())
        os.replace(temporary, dst)
    except OSError:
        if temporary.is_symlink():
            temporary.unlink()
        shutil.copyfile(src, temporary)
        os.replace(temporary, dst)
    return True
