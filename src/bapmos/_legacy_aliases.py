"""Old checkpoints store their bandit sampler as a pickle under `bapmos.optimization.*`.
That package is now `bapmos.legacy.optimization`, so the old name has to keep importing."""

import importlib
import importlib.util
import sys

OLD = "bapmos.optimization"
NEW = "bapmos.legacy.optimization"


class _OldNameFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == OLD or fullname.startswith(OLD + "."):
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        # return the real module, so classes are the same objects under both names
        return importlib.import_module(NEW + spec.name[len(OLD):])

    def exec_module(self, module):
        pass


def install():
    """Add the finder once."""
    if not any(isinstance(f, _OldNameFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _OldNameFinder())
