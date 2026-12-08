"""``python -m popstatgensim.checks.symbolic <items.json>``: check a document's identity steps
from the psgw extractor's JSON and print the per-item report (see :mod:`.document`)."""

import sys

from .document import main

sys.exit(main())
