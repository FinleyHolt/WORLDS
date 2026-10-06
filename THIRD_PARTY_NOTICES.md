# Third-party notices

WORLDS is MIT-licensed ([`LICENSE`](LICENSE)). The files below carry code or
data from other projects under those projects' terms.

| Path | Source | License |
| --- | --- | --- |
| `baselines/geonav/` | GeoNav, [Xhtshr/geonav-official](https://github.com/Xhtshr/geonav-official) at commit `925fe1a76c096d89d35a9736f4a98efe1c9c92ce`: `prompts.py` copies `scenegraphnav/prompt/geonav_cot.py` and `LANDMARK_DESCRIPTION` and `PLANNER_PROMPTV2` from `scenegraphnav/prompt/navgpt.py` verbatim; `scene_graph.py` ports `scenegraphnav/city_scene_graph.py` and the graph half of `scenegraphnav/llm_controller.py`; `cognitive_map.py` ports `gsamllavanav/maps/landmark_nav_map.py`, `landmark_map.py`, `tracking_map.py` and the colour half of `gsam_map.py`; and `policy.py` ports `scenegraphnav/agent.py::GeonavAgent.run` | MIT |
| `worlds/perception/ortho/ground_level.py` (CityNav block values) | CityNav, [water-cookie/citynav](https://github.com/water-cookie/citynav): `gsamllavanav/mapdata.py` | MIT |
| `worlds/llm/vendor/qwen3coder_tool_parser.py` | vLLM, [vllm-project/vllm](https://github.com/vllm-project/vllm): `vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py`, taken from the identical copy in [huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/qwen3coder_tool_parser.py), trimmed | Apache-2.0 |
| `worlds/perception/viz/data/w2c.txt` | The color-name lookup table of J. van de Weijer, C. Schmid, J. Verbeek, D. Larlus, "Learning Color Names for Real-World Applications," IEEE TIP 18(7), 2009 | Distributed by the authors for research use; no license stated |
| `tiles/citynav_2m_osmv3/` | Derived from OpenStreetMap, © OpenStreetMap contributors | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| `third_party/citynav` (submodule) | CityNav, [water-cookie/citynav](https://github.com/water-cookie/citynav) | MIT |

## GeoNav

```
MIT License

Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## CityNav

```
MIT License

Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## vLLM

`worlds/llm/vendor/qwen3coder_tool_parser.py` is Copyright contributors to the
vLLM project, licensed under the Apache License, Version 2.0, whose full text
is in [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt). The file is
trimmed to its non-streaming entry points; its header lists what was removed.
