"""The project's two original test suites, collected through this folder.

preprocessors/test_srm_filters.py uses a relative import, so it only runs
when the project is imported as the `deeptruth_pipeline` package. Re-exporting
its tests here (after conftest.load_pipeline_package) lets the whole project
be tested with one command on any machine, whatever the checkout folder is
called. The originals are unchanged.
"""
import importlib.util

from conftest import ROOT, load_pipeline_package

load_pipeline_package()

# 7 SRM noise-filter tests (Module 8).
from deeptruth_pipeline.preprocessors.test_srm_filters import (  # noqa: E402,F401
    test_extract_features_matches_vector,
    test_feature_vector_is_deterministic_and_ordered,
    test_filters_are_zero_mean,
    test_filters_discriminate_noise,
    test_patch_pooling_beats_global_pooling_on_realistic_splice,
    test_real_vs_synthetic_edge_case,
    test_to_grayscale_shape_and_range,
)

# 3 fitted-head tests (released image/audio/video/AV heads).
_spec = importlib.util.spec_from_file_location("original_fitted_heads_tests",
                                               ROOT / "TEST" / "test_fitted_heads.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
ReleasedHeadsTest = _module.ReleasedHeadsTest
