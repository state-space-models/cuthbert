"""Ship the top-level source dir in regular wheels, but not in editable ones.

The source lives at the repository root, outside this package directory, so a
regular wheel has to force-include it. An editable wheel must not: it already
gets a `.pth` file pointing at the repository root (`dev-mode-dirs`), and a copy
in site-packages would shadow the working tree.
"""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Force-include the source package in non-editable wheels only."""

    def initialize(self, version, build_data):
        """Add the source package to the wheel unless it is editable."""
        name = self.metadata.name
        source = Path(self.root, "..", "..", name)
        # Absent when building from the sdist, which holds the package already.
        if version != "editable" and source.is_dir():
            build_data["force_include"][str(source)] = name
