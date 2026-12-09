"""Reading YAML as YAML 1.2 would: the loader the study sheets and the translation files share.

PyYAML is imported when the loader is first built, so the package imports without it.
"""

from __future__ import annotations

import re

__all__ = ["yaml_loader"]


def yaml_loader():
    """A safe YAML loader in which only ``true`` and ``false`` are booleans.

    PyYAML implements YAML 1.1, where ``on``, ``off``, ``yes`` and ``no`` are booleans too: a
    sheet's ``assortment: {on: y}`` would read as ``{True: y}`` and a symbol's ``on:`` key would
    be lost. The study sheets `cli.read_sheet` reads, and the translation files of the checks
    (`checks.translation`), are read as YAML 1.2 would read them.
    """
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    tag = "tag:yaml.org,2002:bool"
    Loader.yaml_implicit_resolvers = {
        ch: [(t, rx) for t, rx in resolvers if t != tag]
        for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()}
    Loader.add_implicit_resolver(tag, re.compile(r"^(?:true|false)$"), list("tf"))
    return Loader
