"""Import the project root as the `deeptruth_pipeline` package.

The checkout folder may be named after the repository (with dashes), so the
package is loaded from its path, the same way server/app/_dtp.py does it.
Kept separate from conftest.py so scripts can use it without starting the
test fixtures.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_pipeline_package():
    if "deeptruth_pipeline" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "deeptruth_pipeline", ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(spec.name, None)
            raise
    return sys.modules["deeptruth_pipeline"]
