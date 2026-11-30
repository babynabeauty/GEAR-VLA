# Third-party notices

The top-level Apache-2.0 license covers original GearVLA contributions. The following notices apply to code and assets distributed in this source tree.

| Included material | Local files | Terms and source |
| --- | --- | --- |
| LAPA | `lapa/attention.py`, `model.py` and `nsvq.py` under `src/gear_vla/models/action_tokenizer/` | MIT. Copyright (c) 2024 Seonghyeon Ye and Joel Jang. The attention implementation also draws on Phenaki, copyright (c) 2022 Phil Wang, MIT. [LAPA](https://github.com/LatentActionPretraining/LAPA/tree/46aca51d7faebcec02d7d323bbb3820c2df07bc6/laq/laq_model) · [Phenaki](https://github.com/lucidrains/phenaki-pytorch/blob/9415d4e6e808d941f827c2926e72f43a434eedb1/phenaki_pytorch/attention.py) |
| NSVQ | `lapa/nsvq.py` | MIT. Copyright (c) 2022-present Mohammad Hassan Vali. LAPA provides the intermediate adaptation. [NSVQ source notice](https://github.com/MHVali/Noise-Substitution-in-Vector-Quantization/blob/7773db022304c1d2b789900244363a5726829964/LICENSE.txt) |
| UniVLA | `lapa/blocks.py` and `lapa/univla.py` | Apache-2.0. GearVLA packages the attention blocks and latent action model for its codec. [Upstream source](https://github.com/OpenDriveLab/UniVLA/tree/0ab9e9dd3074ffa14fdd1a00aa2aa84e4f8e1352/latent_action_model/genie/modules) |
| OpenPI and msgpack-numpy | `src/gear_vla/serving/serialization.py` and `packages/gear-vla-client/src/gear_vla_client/serialization.py` | OpenPI is Apache-2.0. Its NumPy serialization credits msgpack-numpy, copyright (c) 2013-2022 Lev E. Givon, BSD-3-Clause. Both distributions ship both licenses. [OpenPI source](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/src/openpi_client/msgpack_numpy.py) · [BSD conditions and disclaimer](https://github.com/lebedov/msgpack-numpy/blob/20c5e5b4730d910ce3b51433598f978bd5dbb12e/LICENSE.md) |
| StarVLA | `examples/libero/evaluate.py` and `examples/libero/runtime_environment.py` | Copyright (c) StarVLA Team. The upstream license includes attribution and commit-history conditions. [Upstream terms](https://github.com/starVLA/starVLA/blob/fcb00759f3b0fcc02aae71cc67aa7a3306317d5a/LICENSE) · [Publication history](docs/release/third_party_audit.md) |
| InternVL and FastChat | The InternVL configuration and modeling modules and `conversation.py` under `src/gear_vla/models/iflybot_vlm/modeling/` | InternVL is MIT, copyright (c) 2023 OpenGVLab. The FastChat conversation template is Apache-2.0. [InternVL license](https://github.com/OpenGVLab/InternVL/blob/2410d1dbf208f0e799459aff9376e5747dbf41a2/LICENSE) · [FastChat license](https://github.com/lm-sys/FastChat/blob/587d5cfa1609a43d192cedb8441cac3c17db105d/LICENSE) |
| Physical Intelligence FAST | `third_party/physical_intelligence_fast/` | The upstream model card specifies Apache-2.0 for the tokenizer and processor. The distribution includes the license and model card. [Upstream model card](https://huggingface.co/physical-intelligence/fast/blob/ec4d7aa71691cac0b8bed6942be45684db2110f4/README.md) |

The GearVLA WebSocket server also adapts OpenPI’s response timing and error handling. [OpenPI serving implementation](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/serving/websocket_policy_server.py)

The license texts are in `third_party/licenses/`, `packages/gear-vla-client/licenses/` and the FAST directory. In an installed model wheel, the notices and license copies are under `share/gear-vla/`. The standalone client installs its notices under `share/gear-vla-client/`.

## Separately obtained software and artifacts

Full-model workflows load VGGT from the upstream Git revision specified in `requirements/vggt.txt`. The GearVLA source tree and wheels contain the import adapter and a reference copy of the VGGT agreement. The VGGT implementation, including its transitive geometry and tracking code, is installed from upstream. Its agreement includes an acceptable-use policy. [VGGT agreement for the pinned revision](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/LICENSE.txt)

The model checkpoints, external LAPA checkpoint, normalization files and LIBERO/RLDS datasets have separate owners and terms. The external artifact manifest records which inputs each workflow uses.
