# VGGT backend

GearVLA uses the VGGT aggregator from [facebookresearch/vggt at the pinned revision](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce).
Install it in the model environment with `python -m pip install -r requirements/vggt.txt` from the source checkout. For a wheel-only install, use `python -m pip install "vggt @ git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce"`. The client, debug model and FAST tokenizer do not require this dependency.

The source distribution includes this import adapter and a copy of Meta's [VGGT agreement](LICENSE.txt). The VGGT implementation and its transitive source files come from the upstream installation. Model construction keeps the existing `vggt_model.aggregator` parameter names and loads the geometry weights from the supplied compatible GearVLA checkpoint.

For the 41 upstream Python files carried in preview `15fca58`, comparison against this revision produced identical Python syntax trees after translating the package import prefix. The other four Python files in that directory were package markers and the GearVLA import adapter.

The pinned agreement permits redistribution under its terms and incorporates an acceptable-use policy. The upstream project distinguishes its original and commercial checkpoints. Anyone supplying weights must identify the exact checkpoint and its applicable terms. [Upstream licensing notes](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/README.md)
