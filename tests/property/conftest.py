"""Register the default and deep Hypothesis profiles."""

import os

from hypothesis import HealthCheck, settings

_CHECK = [HealthCheck.too_slow, HealthCheck.function_scoped_fixture]
settings.register_profile("default", max_examples=100, deadline=None, suppress_health_check=_CHECK)
settings.register_profile("deep", max_examples=2000, deadline=None, suppress_health_check=_CHECK)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
