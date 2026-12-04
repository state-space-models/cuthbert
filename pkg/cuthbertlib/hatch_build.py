"""Hatch build hook that packages the top-level `cuthbertlib` source dir."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Include the source package in wheels and resolve the README symlink in sdists."""

    def initialize(self, version, build_data):
        """Adjust the files of the artifact being built."""
        force_include = build_data["force_include"]
        if self.target_name == "sdist":
            # An sdist stores symlinks as links, and the README link points
            # outside the archive, so ship the file it points at instead.
            for source in [s for s in force_include if Path(s).is_symlink()]:
                target = Path(source).resolve()
                if not target.exists():
                    raise RuntimeError(f"Symlink {source} points at missing {target}")
                force_include[str(target)] = force_include.pop(source)
            return
        # Editable installs reach the source through a .pth file (dev-mode-dirs);
        # a copy in site-packages would shadow the working tree.
        if self.target_name != "wheel" or version == "editable":
            return
        # A wheel built from the sdist: the sdist already holds the package.
        if Path(self.root, "PKG-INFO").is_file():
            return
        # A wheel built from the workspace: the source sits two levels up.
        name = self.metadata.name
        source = Path(self.root, "..", "..", name)
        if not source.is_dir():
            raise RuntimeError(f"Cannot find the {name} source dir at {source}")
        force_include[str(source)] = name
