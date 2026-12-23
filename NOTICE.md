# SpatialAfford · Code and data credits

The [MIT license](LICENSE) covers SpatialAfford's original code. The following
credits identify the tools and data included from other projects.

## SceneFun3D toolkit

SpatialAfford includes code from the [SceneFun3D toolkit](https://github.com/SceneFun3D/scenefun3d),
copyright © 2024 SceneFun3D. Its [MIT license and copyright notice](LICENSE.SceneFun3D)
are included with this distribution.

- [Data utilities](spatialafford/data/scenefun3d/) include the upstream parser,
  data paths and pose interpolation helpers. SpatialAfford adapts the parser's
  imports and pose handling.
- [Affordance grounding evaluation](evaluation/eval/affordance_grounding/)
  includes the benchmark labels, mask encoding helpers and adapted evaluation
  scripts. The source files retain their upstream attribution comments.

## SceneFun3D validation data

[SceneFun3D](https://scenefun3d.github.io/) is the work of Alexandros Delitzas,
Ayça Takmaz, Federico Tombari, Robert W. Sumner, Marc Pollefeys and Francis
Engelmann, published at CVPR 2024. The [dataset license](https://scenefun3d.github.io/documentation/license/)
is [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

| Included files | Source and processing |
| --- | --- |
| [Instruction parses](assets/parsing/) | We retained the text and identifiers of 445 validation instructions, grouped them by scene and added model-generated fields for objects, affordances and relations. |
| [Scene vocabularies](assets/scene_object_vocab/) | We used a vision-language model on sampled RGB frames from the same 30 scenes and stored object names, counts and sampling metadata. |

Users obtain the scans, RGB-D sequences, evaluation masks and model weights
separately. When downloading SceneFun3D, follow the [official data terms](https://scenefun3d.github.io/documentation/license/),
including the linked ARKitScenes terms and code of conduct. External packages
and model checkpoints have their own licenses.
