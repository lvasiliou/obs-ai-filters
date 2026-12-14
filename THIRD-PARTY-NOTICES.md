# Third-party notices

The source code of obs-ai-filters is MIT licensed (see `LICENSE`). Binary
releases bundle or link the components below; their licence texts are in the
`licenses` folder of each release zip.

| Component | Used as | Licence |
| --- | --- | --- |
| [OBS Studio / libobs](https://github.com/obsproject/obs-studio) | Linked at build time (not bundled) | GPL-2.0-or-later |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) 1.22.1, DirectML build | `onnxruntime.dll` | MIT |
| [DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) 1.15.4 | `DirectML.dll` | Microsoft DirectML licence (redistributable inside applications for Windows) |
| MediaPipe selfie segmentation model, ONNX conversion from [obs-backgroundremoval](https://github.com/royshil/obs-backgroundremoval) 1.3.0 | `data/models/mediapipe.onnx` | Apache-2.0 |
| DeepFilterNet3 streaming ONNX export from [grazder/DeepFilterNet](https://github.com/grazder/DeepFilterNet) (original by Hendrik Schröter, [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet)) | `data/audio-models/deepfilternet3.onnx` | MIT or Apache-2.0 |

Because the compiled plugin links libobs, the binary as a whole is
distributed under the terms of the GPL, version 2 or later. The complete
corresponding source is this repository at the tag matching the release.
