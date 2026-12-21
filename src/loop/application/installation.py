"""Report the Loop distribution metadata visible to the running interpreter."""

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

from .. import constants


@dataclass(frozen=True, slots=True)
class Installation:
    """Describe the running package using Python distribution metadata.

    Args:
        version (str): Installed version or source checkout version label.
        state (str): Installed distribution or source checkout.
    """

    version: str
    state: str

    @classmethod
    def discover(cls) -> Installation:
        """Read the distribution version, falling back to a source checkout.

        Returns:
            Installation: Observed package version and installation state.
        """
        try:
            installed_version = version(constants.APP_NAME)
        except PackageNotFoundError:
            return cls("development", "source checkout")
        return cls(installed_version, "installed distribution")
