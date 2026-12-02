# Third-party notices

LoopVGGT's original code is provided under the [MIT License](LICENSE). That
license does not replace the licenses of upstream models, model weights,
evaluation code, datasets, or dependencies. Upstream sources and weights are
downloaded separately; their original license files remain in their checkouts.

| Component | Pinned source | Upstream license |
| --- | --- | --- |
| VGGT | [a288dd0](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce) | [VGGT License and Acceptable Use Policy](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/LICENSE.txt) |
| Pi3 | [9fa3ddb](https://github.com/yyfz/Pi3/tree/9fa3ddb3f8d53041f8b2738df404f62223bbaa7b) | [BSD 3-Clause](https://github.com/yyfz/Pi3/blob/9fa3ddb3f8d53041f8b2738df404f62223bbaa7b/LICENSE) |
| Depth Anything 3 | [3d835ec](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) | [Apache 2.0](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/LICENSE) |
| MapAnything | [3d10cf7](https://github.com/facebookresearch/map-anything/tree/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9) | [Apache 2.0](https://github.com/facebookresearch/map-anything/blob/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9/LICENSE) |
| VGGT-Omega | [39a0cb8](https://github.com/facebookresearch/vggt-omega/tree/39a0cb8af88554f15ddcb5354cd52bde588fa014) | [FAIR Noncommercial Research License and Acceptable Use Policy](https://github.com/facebookresearch/vggt-omega/blob/39a0cb8af88554f15ddcb5354cd52bde588fa014/LICENSE) |
| UniCeption | [0.1.7 / 802ebc1](https://github.com/castacks/UniCeption/tree/802ebc1783d71bbaa9d139c88d87d062ad18ce62) | [BSD 3-Clause](https://github.com/castacks/UniCeption/blob/802ebc1783d71bbaa9d139c88d87d062ad18ce62/LICENSE) |
| DTUeval-python | [f30552a](https://github.com/chenxiex/DTUeval-python/tree/f30552a262ddeba8cd95da5e91e8e02e961423f8) | [MIT](https://github.com/chenxiex/DTUeval-python/blob/f30552a262ddeba8cd95da5e91e8e02e961423f8/LICENSE) |

VGGT's custom terms and VGGT-Omega's noncommercial research terms continue to
apply when those models are used through LoopVGGT. The MIT license for the
wrapper code does not grant additional rights to those materials. Model weights
may also have model-card terms and access conditions; follow the official model
pages linked in `configs/checkpoints.json`.

The DA3 benchmark utilities patch retains the upstream Apache 2.0 attribution.
Model adapters call upstream preprocessing, inference and geometry routines;
those routines retain their upstream attribution. Dependencies downloaded by
pip retain their own licenses. Bundled components within upstream repositories
(including DINO and CroCo-derived modules) retain the notices provided there.

Please acknowledge the upstream models and evaluation projects when reporting
results, in addition to citing LoopVGGT's forthcoming paper,
*Training-Free Looped Vision Geometry Transformers*.
