"""A tile-store worker process: ``python -m popstatgensim.founders._tile_worker <job>`` decodes
the job's tiles into the tile file being written (`treeseq.TreeSequenceHaplotypes.use_tile_store`).
"""

import sys

from .treeseq import _worker_main

if __name__ == "__main__":
    _worker_main(sys.argv[1])
