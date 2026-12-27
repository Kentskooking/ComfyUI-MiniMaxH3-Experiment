from contextlib import contextmanager
import errno
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import SafetensorError

import folder_paths


def output_relative(path):
    return path.relative_to(Path(folder_paths.get_output_directory()).resolve()).as_posix()


def file_fingerprint(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size


@contextmanager
def staged_output(target):
    # Keep the temporary file on the destination volume for atomic replacement.
    with TemporaryDirectory(prefix=".h3-", dir=target.parent) as folder:
        temporary = Path(folder) / "pending.tmp"
        yield temporary
        temporary.replace(target)


def annotated_path(value, default_dir):
    name, directory = folder_paths.annotated_filepath(value)
    if directory is None and Path(name).is_absolute():
        return Path(name).resolve()
    try:
        return Path(folder_paths.get_annotated_filepath(value, default_dir=default_dir)).resolve()
    except ValueError:
        raise ValueError("Invalid file path. Choose a file inside the selected folder.") from None


@contextmanager
def file_errors(action):
    """Keep native file errors, which can include full paths, out of node results."""
    try:
        yield
    except FileNotFoundError:
        raise FileNotFoundError(f"Cannot {action}. File not found.") from None
    except PermissionError:
        raise PermissionError(f"Cannot {action}. Check file permissions.") from None
    except InterruptedError:
        raise InterruptedError(f"Cannot {action}. Operation interrupted.") from None
    except SafetensorError:
        raise OSError(f"Cannot {action}. Check the safetensors file and available disk space.") from None
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise OSError(f"Cannot {action}. The disk is full.") from None
        raise OSError(f"Cannot {action} ({type(exc).__name__}).") from None
