from core.plugins import modules
from experiment_profiles.base_profile import BaseExperimentProfile


def experiments():
    """Return every experiment profile that has a screen label."""
    list(modules("experiment_profiles"))
    found = [c() for c in BaseExperimentProfile.__subclasses__() if c.label]
    return sorted(found, key=lambda p: (p.order, p.name))
