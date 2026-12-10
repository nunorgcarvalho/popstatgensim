"""The package's profile families (the code part of profiles).

Each module defines `PopulationFamily` or `AscertainmentFamily` subclasses; importing it
registers them by their ``kind``. The registry imports this package before reading a population
or ascertainment version, so add each new family module to the imports below.
"""

from . import generations, generic, uniform, window  # noqa: E402,F401
from . import ukb_like  # noqa: E402,F401  (uk_1900_1970, ukb_centers)
