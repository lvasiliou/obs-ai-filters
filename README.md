# obs-ai-filters

Two AI filters for OBS Studio 33 on Windows, both running on ONNX Runtime:

- **AI Background (blur / replace)**, a video filter that finds the person in
  a camera feed and blurs, replaces or removes everything else.
- **Studio Filter (AI voice clean-up)**, an audio filter that removes
  background noise and room echo from a microphone.

Both ship in one plugin module, which is named `obs-ai-background` (that is
the DLL, install folder and log prefix you will see).

## AI Background (video)

Add **AI Background (blur / replace)** as a filter on any video source.

| Background mode | Result |
| --- | --- |
| Blur | Background blurred, person sharp. The blur ignores the person's pixels, so there is no colour halo around them. |
| Replace with image | Any image, scaled to cover the frame. |
| Replace with colour | Solid colour. |
| Remove (transparent) | Background becomes transparent so sources below show through. |

### Mask controls

The model's mask is low resolution (256x144 for the bundled model), so the
filter refines it against the picture before use: the edge is pulled onto
real colour boundaries such as hair or skin against a wall. Four sliders
tune the result:

| Control | Default | Effect |
| --- | --- | --- |
| Threshold | 0.60 | Where the cut falls. Raise it (0.7-0.8) to cut closer if a fringe of background shows around you; lower it if ears, glasses or fingers get eaten. |
| Edge softness | 0.15 | Width of the transition between person and background. |
| Edge shrink | 30 | Pulls the mask edge inwards before refinement, to remove the rim of untouched background the model leaves around ears and hair. Raise it if a rim remains; lower it if ears or hair get cut. |
| Temporal smoothing | 0.30 | Blends each mask with the previous one to calm edge flicker. Higher values trail behind fast movement. |

Where you and the background are similar in colour the refinement has less
to work with, so that part of the edge stays softer.

### AI engines

**Built-in (ONNX Runtime, GPU accelerated)** is the default. Inference runs
inside OBS on the GPU through DirectML, which works on any DirectX 12 card
(NVIDIA, AMD, Intel), and falls back to the CPU. The bundled
`mediapipe.onnx` takes about 4 ms per mask on the GPU.

You can load your own `.onnx` file. Requirements: one float32 image input
(NCHW or NHWC, 3 channels) and a first output that is either a 1-channel
matte or 2-channel background/person scores. Pick the matching input
normalisation. Recurrent models such as RVM (several inputs) are not supported.

**Local server or cloud API (HTTP)** sends each frame as a JPEG in a
`multipart/form-data` POST and expects an image back. If the reply has an
alpha channel, the alpha is the mask; otherwise its brightness is. Two presets:

- *Local rembg server*: `pip install "rembg[cli]"` then `rembg s --port 7000`.
  No key, nothing leaves the PC.
- *remove.bg*: paste your API key. It is sent as `X-Api-Key` over HTTPS.

Any other endpoint with the same contract works: set the URL, form field
name, extra form fields, and whether the key goes in `Authorization: Bearer`
or `X-Api-Key`.

Things to know about the HTTP engine:

- Hosted APIs usually bill per image. The "minimum time between requests"
  setting is the rate limit; the remove.bg preset sets it to 2000 ms. The mask
  only updates that often, so cloud is fine for a still presenter and poor for
  movement. Failed requests back off for up to 10 s.
- The key is stored unencrypted in the OBS scene collection file.
- A key is never sent over plain `http://` except to localhost, and redirects
  are not followed when a key is set.

The status line at the bottom of the filter settings shows which engine and
device are active, the time per mask, or the last error. Details also go to
the OBS log with the prefix `[obs-ai-background]`.

## Studio Filter (audio)

Add **Studio Filter (AI voice clean-up)** to your microphone. In a default
OBS setup the microphone is the **Mic/Aux** source in the Audio Mixer, not
the camera: click the three dots next to Mic/Aux, choose **Filters**, and
add it there. A filter on the camera source only affects the camera's own
audio.

The filter is a small voice channel strip, in this order:

1. **Noise removal.** DeepFilterNet3, a full-band 48 kHz speech enhancement
   model, keeps the voice and removes fans, keyboard noise, hum and some room
   reverb.
2. **Voice EQ**, shaped by the chosen style.
3. **Auto level.** Sets the overall volume the way a hand on a fader would:
   it follows your speech level slowly, ignores pauses and gaps between
   words, and brings speech to the target.
4. **Room reduction.** A downward expander that turns down what sits well
   below the voice: the tail of the room that noise removal leaves behind
   and that compression would otherwise lift back up.
5. **Compressor.** Evens out word-to-word differences.
6. **De-esser** (Podcast style). Turns down harsh "s" sounds that the
   brighter EQ would otherwise exaggerate.
7. **Limiter.** Holds peaks under -1 dBFS.

Two voice styles:

| Style | EQ at 50 % style amount | Dynamics at 50 % |
| --- | --- | --- |
| Natural | Rumble cut at 80 Hz, -3.5 dB at 320 Hz (boxiness), +2 dB at 3.8 kHz, +2.5 dB of air | Light 2.25:1 compression |
| Podcast | Rumble cut at 70 Hz, +2.5 dB of warmth at 130 Hz, -4 dB at 350 Hz, +2.5 dB at 4.5 kHz, +3 dB of air | 3.5:1 compression with fast attack, more makeup gain, de-esser. Comes out slightly louder and denser. |

| Control | Default | Effect |
| --- | --- | --- |
| Noise removal | 95 % | Mix between the original and the cleaned signal. The model removes room reverb as well as noise, so lower values sound more like the room; 100 % is driest but the most likely to sound processed. |
| Voice style | Natural | See above. |
| Style amount | 50 % | How strongly the style's EQ and compression apply. Turn it down if Podcast sounds too much like a radio station; 0 % leaves the rumble cut and very light compression. |
| Room reduction | 50 % | How hard the room tail between and after words is turned down. Higher is drier and more "studio"; too high can clip the ends of quiet words. |
| Auto level | on | Normalises speech volume. Range is -12 to +30 dB of gain. |
| Target level | -18 dB | Level auto level aims for (dBFS). |
| Microphone channels | Mix all | **Mix all**: channels are averaged, cleaned once, and the result goes to every channel. **Left / Right only**: uses one channel; try this on laptop microphone arrays, where mixing the capsules can dull the sound. **Each channel separately**: one model per channel, for true stereo sources only. On a microphone it sounds phasey, because two models make slightly different decisions on nearly identical channels. |

The status text under the controls shows whether the model is running and,
after **Refresh status**, what happened over the last second: input level,
how many dB noise removal took off, and the current auto level gain. If it
says no audio is reaching the filter, it is on the wrong source.

Things to know:

- OBS audio must be at 48 kHz (Settings > Audio > Sample Rate, the default).
  At 44.1 kHz the filter passes audio through unchanged and says so in its
  status line.
- The model looks 32 ms ahead. The filter shifts the audio timestamps back by
  that amount, so sync with video is kept; monitoring your own voice through
  OBS will sound that much later.
- It runs on the CPU on purpose: one 10.7 ms frame takes under 1 ms on one
  core, less than a GPU round trip would.
- Remove or disable other gain, compressor and noise filters on the same
  source, or put them after this one; auto level will fight a gain filter
  placed before it.
- It is trained for speech. Music and other non-speech sound will be
  treated as noise.
- EQ can reduce boxiness but cannot remove it: a laptop microphone array in
  a reflective room will still sound like one. A closer microphone helps
  more than any filter.

Measured in a standalone test with synthesised speech: white noise at 10 dB
SNR dropped by 38 dB in noise-only passages at 100 % noise removal; speech
fed in at -45, -19 and -6 dBFS came out between -21 and -18.5 dBFS in both
styles; once settled, the auto level gain stayed within 2 dB; peaks stayed
below -1 dBFS. With simulated room reverb sitting 37 dB below the voice, the
defaults put it 58 dB below (Natural) and 54 dB below (Podcast). These are
measurements, not listening tests.

Log lines for this filter use the prefix `[obs-ai-studio-filter]`.

## Build

Needs Visual Studio with the C++ workload, Git, and OBS Studio installed.

```powershell
.\scripts\fetch-deps.ps1
```

```powershell
.\scripts\build.ps1
```

`fetch-deps.ps1` downloads the libobs headers matching your installed OBS,
ONNX Runtime (DirectML build), the DirectML redistributable and the two models, and
generates `obs.lib` from your installed `obs.dll`. If the project lives in a
deeply nested folder, give the build a short path:
`.\scripts\build.ps1 -BuildDir C:\b\aibg`.

The result is staged in `dist\obs-ai-background`.

## Install

**From a release:** download the zip from the
[Releases page](https://github.com/lvasiliou/obs-ai-filters/releases), close
OBS, and copy the `obs-ai-background` folder inside it into
`C:\ProgramData\obs-studio\plugins\`. `INSTALL.txt` in the zip has the
details.

**From a local build:** close OBS, then:

```powershell
.\scripts\install.ps1
```

This copies the staged folder to
`%ProgramData%\obs-studio\plugins\obs-ai-background`. Remove it with
`.\scripts\install.ps1 -Uninstall`.

## Limits

- Windows only (DirectML, WinHTTP, WIC).
- SDR only; HDR sources are processed as sRGB.
- CUDA appears in the device list but needs a CUDA build of ONNX Runtime
  dropped in place of the bundled one; otherwise it falls back to DirectML.

## How the video filter works

The render thread captures the source into a texture, downsizes a copy to the
model's input size, reads it back and hands it to a worker thread. The worker
runs the engine and publishes a mask. The render thread uploads the newest
mask, refines it at half resolution with a joint bilateral filter guided by
the full-resolution picture, and composites on the GPU. A slow engine lowers
the mask rate, never the frame rate.

## Licence

The source code in this repository is released under the [MIT licence](LICENSE).

Nothing third-party is stored in the repository; `fetch-deps.ps1` downloads
it, and each piece keeps its own licence:

| Component | Licence |
| --- | --- |
| OBS Studio / libobs (headers, linked at build) | GPL-2.0-or-later |
| ONNX Runtime | MIT |
| DirectML redistributable | Microsoft DirectML licence |
| MediaPipe selfie segmentation model | Apache-2.0 |
| DeepFilterNet3 model (streaming ONNX export from the grazder/DeepFilterNet fork) | MIT or Apache-2.0 |

Full attributions are in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

A compiled plugin links against libobs, so if you distribute binaries, the
GPL's terms apply to that combined work. MIT is GPL-compatible, so this is
allowed; it just means binary releases must also meet the GPL.
