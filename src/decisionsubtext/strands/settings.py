"""Read the pilot's own declarations in `config/strands/`."""

from functools import partial

from decisionsubtext import config

FOLDER = "strands"
load_config = partial(config.load_config, folder=FOLDER)
versions = partial(config.versions, folder=FOLDER)
run_identity = partial(config.run_identity, folder=FOLDER)
