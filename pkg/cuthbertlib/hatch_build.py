"""Build hook for packages whose source lives at the repository root.

The source dir sits two levels up, outside this package directory, so:

- A regular wheel built from the workspace force-includes it. A wheel built
  from the sdist must not, since the sdist already holds the package at its top
  level and the path two levels up then points outside the sdist.
- An editable wheel never includes it: it gets a `.pth` file pointing at the
  repository root (`dev-mode-dirs`), and a copy in site-packages would shadow
  the working tree.
- An sdist stores symlinks as links, and links that leave the archive make it
  impossible to unpack. The README here is one, so ship the file it points at.
  Only symlinks that are themselves force-include sources are resolved, not
  symlinks inside a force-included directory.
"""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Include the source package in wheels and resolve the README symlink in sdists."""

    def initialize(self, version, build_data):
        """Adjust the files of the artifact being built."""
        force_include = build_data["force_include"]
        if self.target_name == "sdist":
            for source in [s for s in force_include if Path(s).is_symlink()]:
                target = Path(source).resolve()
                if not target.exists():
                    raise RuntimeError(f"Symlink {source} points at missing {target}")
                force_include[str(target)] = force_include.pop(source)
            return
        if self.target_name != "wheel" or version == "editable":
            return
        name = self.metadata.name
        if Path(self.root, "PKG-INFO").is_file():  # Built from the sdist.
            return
        source = Path(self.root, "..", "..", name)
        if not source.is_dir():
            raise RuntimeError(f"Cannot find the {name} source dir at {source}")
        force_include[str(source)] = name
