# cattrace

Turns the kitten in the source clip (`$CAT_DATA/video/cat.mp4`) into the page's data files:

- `src/cat/cat-wire.json`: the cat drawn by the recipe of CHIMERA's 3D head (`wire.py`): rings by
  height, verticals over the face and chest, meridians round the back, the midline profile, and the
  features (ear patches, eyeballs and lids, nose, mouth, muzzle, markings). Shell points carry the
  still's brightness and colour (format in `wire.py`'s docstring).
- `src/cat/cat-lines.json`: the traced lines lifted onto the shell. The page draws its glints
  and whiskers; `throat.ts` fits the throat to its mouth and nose.
- `src/cat/cat-rings.bin`: the shell's dense slices, 0.15 units apart (`export.py`). The page does
  not draw them; `throat.ts` and `perform_check.ts` check the throat lies inside them.
- `src/cat/throat.generated.json`: CHIMERA's throat (tongue, airway, soft palate, epiglottis, larynx
  and windpipe) as the 3D head draws it at rest, fitted into the cat. Never edited: `throat.ts`
  writes it by running the head's own renderer with a recorder in place of its line kit.
- `src/cat/sing-track.generated.json`: the throat singing along to the video's sound, as CHIMERA's
  articulation every 1/30 s (see "The throat singing along").
- `src/cat/throat-poses.generated.json`: the same song as the page draws it without the engine, as
  blendable poses of the throat's lines (`poses.py`, see "Play on the page").
- `src/cat/motion-track.generated.json`, `src/cat/motion-shapes.generated.json`: the kitten's own
  motion and the shapes it is drawn with (see "The kitten's own motion").
- `src/cat/paws-track.generated.json`: the front paws per frame (see "The paws").

## Environment

- `CAT_DATA`: the folder of the bulk inputs and outputs, outside the checkout. The only input is the
  source clip at `$CAT_DATA/video/cat.mp4`; the scripts write `frames/`, `work/` and `report/` next
  to it. Every script reads this variable.
- Python 3.12 in a venv, named by `PY` for the shell scripts:
  `uv venv ~/.cache/chimera-cat/venv --python 3.12`, then
  `uv pip install numpy scipy pillow scikit-image opencv-python-headless torch torchvision "transformers==4.46.3" huggingface_hub safetensors timm einops controlnet-aux matplotlib`,
  and `export PY=~/.cache/chimera-cat/venv/bin/python`.
- [Bun](https://bun.sh) 1.4 or later on `PATH` for the TypeScript tools, and `pnpm install` at the
  repository root for their packages.
- ffmpeg, and Chrome for the headless shots.
- A CHIMERA checkout for the two extractors that run its engine (below).

Run the Python steps from this folder and the TypeScript ones from the repository root.

## The CHIMERA checkout

`throat.ts` and `sing_track.ts` run CHIMERA's own engine and head renderer. This repository holds
none of it: they load CHIMERA's modules from a checkout given with `--chimera <path>`
(`chimera.ts`). The committed files were made with upstream
[jamesondh/chimera-vocal-synth](https://github.com/jamesondh/chimera-vocal-synth) at commit
`9ce7771455630d616f29a4aa5cf1e152643ddb75`, with its wasm built:

```sh
git clone https://github.com/jamesondh/chimera-vocal-synth "$CHIMERA"
git -C "$CHIMERA" checkout 9ce7771455630d616f29a4aa5cf1e152643ddb75
(cd "$CHIMERA" && bun install && bun run wasm)   # needs Rust and the wasm32-unknown-unknown target
```

At another commit the tools warn, and their output may differ. Rerun step 7, s2, s3 and s5 after the
cat's files change (the throat is fitted to `cat-lines.json` and `cat-rings.bin`) or after a CHIMERA
change to the head's drawing (`src/ui/render/anatomy3d.ts`) or the engine.

## Pipeline

| step | command | output |
|---|---|---|
| 1 | `$PY reference.py` | `frames/`, aligned-median stills `work/ref_{front,wide,turned,whiskers}.png`, `report/frames.png` |
| 2 | `$PY trace.py && $PY check2d.py` | the 2D trace `work/trace2d.json` (lineart model, about 5 GB peak), `work/trace2d.png` |
| 3 | `$PY whiskers.py` | the right-hand whiskers from frames 191 to 199, `work/whiskers_right.json` |
| 4 | `$PY depth_dav2.py` | Depth Anything V2 disparity `work/dav2_*.npy` |
| 5 | `$PY export.py` | `src/cat/cat-rings.bin` and `src/cat/cat-lines.json` |
| 6 | `$PY wire.py` | `src/cat/cat-wire.json` (`--step`, `--uniform`, `--out` for variants) |
| 7 | `bun tools/cattrace/throat.ts --chimera $CHIMERA` | `src/cat/throat.generated.json`; prints the scale, the placement and how far inside the cat the throat stays |
| 8 | `sh tools/cattrace/final.sh` | the cat performing: `report/final/cat.html`, the checks, `cat-sing.mp4` and `cat-sing-side-by-side.mp4` (see "The cat performing, and the video") |

Steps 2 and 4 download their models from Hugging Face on first use.

## The throat singing along

The page plays the video's own sound; the throat moves as CHIMERA's would to sing it. No sound is
synthesised for the page. Extra Python packages: `uv pip install --python $PY librosa soundfile
praat-parselmouth demucs faster-whisper`. Models: Demucs htdemucs (84 MB) and wav2vec2
`facebook/wav2vec2-xlsr-53-espeak-cv-ft` (1.2 GB, in `~/.cache/chimera-cat/hf`), loaded one at a
time, under 6 GB.

| step | command | output |
|---|---|---|
| s1 | `$PY sing_audio.py` | `work/cat-audio.m4a` (the video's AAC, copied; the site's `public/cat-audio.m4a` is this file), the voice apart (`work/sing/sep/`), its phones and `work/sing/score.json`: the sung syllables (time, pitch, IPA) |
| s2 | `bun tools/cattrace/sing_track.ts --chimera $CHIMERA` | `src/cat/sing-track.generated.json`: CHIMERA's articulation at 30 fps, from `planSong` and the engine's audio-thread ABI |
| s3 | `bun tools/cattrace/throat.ts --chimera $CHIMERA --sing` | the throat drawn for every frame, `work/sing/throat-frames.{json,bin}`; `--frame N` writes one frame in `throat.generated.json`'s format |
| s4 | `$PY sing_mouth.py` | the kitten's mouth opening per frame, `work/sing/mouth.json` (a curve in m2's sheet) |
| s5 | `$PY poses.py` | `src/cat/throat-poses.generated.json` from s3's frames and the rest file; prints the blend's error and how far inside the cat every frame stays |

### Play on the page

Play plays the video's sound from the start and the throat sings with it; Stop, or the end, eases
the throat back to rest (0.3 s). The Throat switch only shows or hides the throat: the song plays
on either way, and Play leaves the switch as it is.
- `src/cat/poses.ts` decodes the pose file: per part of the throat a mean pose plus K offset poses
  with a weight per frame, and the points the blend misses by more than 3 px (at 43 px per unit)
  stored exactly. The pose at a time is linear between frames. The trachea's lowest rings, which
  appear as the larynx rises, fade in over the half step above the trachea's end.
- `src/cat/player.ts` is the clock: the audio element's `currentTime` while the sound plays (paused
  from outside, the throat holds), a timer from the press when the sound is missing, blocked or
  unsupported.
- `src/cat/throat.ts` draws any pose; at rest it is `throat.generated.json`'s.
- The page asks for `/cat-audio.m4a`, which is `public/cat-audio.m4a`. `bundle.ts --audio
  public/cat-audio.m4a` inlines it in the single file as a data URI; without it Play is silent.
- `throat.ts` seats the throat `SEAT` (0.5) units further back than the fit puts it, so the singing
  lips' end stays inside the muzzle. After changing the seat or the head's drawing, rerun 7, s3 and s5.
- `bun tools/cattrace/sing_check.ts --bundle cat.html [--silent silent.html]`, or `--url
  https://smoove.tsx.md`, presses Play headless and checks the drawn song time against the audio clock,
  the stop, the end and the requests.

`src/cat/sing.ts` reads the track: `articAt` (the articulation at a time) and `teleAt` (the vocal
folds' telemetry stand-in the head's `update` takes). Only `throat.ts` uses it; the page draws the
poses. `score.json` holds what was heard, so it stays out of the checkout; the track holds numbers only.

## The kitten's own motion

What the kitten does in each frame, for the page to perform: mouth, each eye's opening, the head's
yaw, pitch and roll, and where the head is in the frame. No model, no new packages.

| step | command | output |
|---|---|---|
| m1 | `$PY motion_track.py` | per frame: the nose (template over zoom and roll), eyes and mouth in the nose's frame, the pose from landmarks and from the outline fit, `work/motion/raw.json` (about 10 min; `--outline` reruns only the outline fit) |
| m2 | `$PY motion_build.py` | `src/cat/motion-track.generated.json` (smoothed per shot, with confidences), `report/motion/curves.png` |
| m3 | `$PY motion_shapes.py` | `src/cat/motion-shapes.generated.json`: the mouth (rest, half, open, teeth) and lids (rest, shut, squint) traced and placed on the cat, `report/motion/shapes.png` |
| m4 | `$PY motion_preview.py` | `report/motion/preview.mp4` (video beside a drawing driven by the track, with the sound), `report/motion/moments.png` |

`motion_common.py` holds the cut list, the pose's convention and the base pose (frame 33 on the shell).

### The paws

Whenever the kitten's front paws show (frames 125–146, 219–247, 267–280, 312–333, 362–394), they are pressed
together, toes up, in front of the chest; in the wide shots its front legs go down in front of the
body and the frame cuts them above the paws.

| step | command | output |
|---|---|---|
| p1 | `$PY paw_track.py` | `src/cat/paws-track.generated.json`: per frame whether the pair is seen and where its toes are (null when not), the frame's lower edge, the fur's and the paws' colours; `report/paws/mask.png` (every frame's mask), `report/paws/curves.png`. It reads the head's place from the motion track, so it runs after m2 |

The pair reads against the fur by colour (far less saturated); the script's docstring has the rules.
`src/cat/paws.ts` draws the legs by the shell's recipe (rings at the shell's spacing, four lines
along each leg, three grooves between the toes, the shell's line style and its fade at the bottom)
and holds the page's rules:
- **Rest** (not playing): sitting, the legs down in front of the chest, the paws on the floor.
- **Raised**: the paws pressed together toes up, the forearms standing under them; a sighting puts
  the toes where the video has them, brought from the head's scale to the paws' depth (the video's
  lens taken as the page's 24°). The forearm swings forwards about the elbow between the two poses.
- **Unseen**: in a shot where the paws show, between that shot's sightings (or at the one there is),
  kept under the frame's lower edge; in a shot where they never show, at rest. Eased over 2 frames.
- The legs cover what is behind them, as the open mouth does: the shell's lines and the throat behind
  a leg dim to 30%, and the profile and features there are not drawn.

The paws are their own group, `paws`, and stay out of the framing: the camera fits the shell and the
features as before.

## The cat performing, and the video

While the song plays, the cat performs the motion track on the sound's clock, as the throat does, and
eases in and out with it (0.3 s); at rest the page is the same picture as before.
`src/cat/perform.ts` holds the rules:
- **Mouth:** the traced mouth blended rest → half → open by the track (extrapolated to 1.05). From
  an opening of 0.08 to 0.3 the shell and feature lines over the open mouth fade (a hole), the outline
  takes the lids' bold style, and from 0.35 the teeth show, each moving with its anchor.
- **Eyes:** each lid blended shut → squint → wide; the pupil and the glints show only inside the
  lid, the glints fade as the eye shuts (0.5 to 0.25), and the ball's outline dims to 45%.
- **Head:** `Bend` turns every point about the origin by the pose, weighted by height: full above
  y = −3, none below −7.5. The shell, the features, the eyeballs and the throat all go through it.
  The shell's neck is as wide as the head, so a shorter band folds it at the strongest roll.
  `perform_check.ts` checks the bend never folds and the throat stays inside, at every frame and
  half frame.
- **Pitch** goes through a soft limit, 24° · tanh(p / 24°): the outline fit overstates the bow
  (+41° at frame 209 becomes +23°).
- **Low confidence:** a value whose confidence is under 0.65 is averaged over its shot's
  neighbours, weighted by their confidence, over up to 6 frames at confidence 0.35 and under. The pose
  is also eased across the video's cuts (σ 1.5 frames).

`song=t` (and `shot.ts --t`) holds the performance at that time too; `bar=0` hides the controls.
`window.__catAt(t, sway)` draws the cat at song time t now, with the idle sway taken from t.

### The page with the video

`/video` (`video=1` in the single file, which has no paths) shows the clip, `public/cat-video.mp4`
(the source remuxed without its sound), beside the cat: two equal squares, side by side in a wide
window and the clip on top in a tall one, clear of the controls. The page fetches the clip whole
when it is first shown and plays it from a blob URL: the site's static assets ignore byte ranges,
and without them Chrome can seek the clip only to 0.
- The sound stays the clock. Play starts the clip in the same tap, muted and inline; while the
  sound plays the clip is set to the sound's time whenever they drift more than 1.5 frames apart.
  At rest, and when held (`song=`, `__catAt`), it shows the frame of that time, ⌊30 t⌋.
- The camera follows the clip's framing: from the front, the head's middle placed where the
  track's `x`, `y` put the kitten's and the head as wide as its `size`, the frame of ⌊30 t⌋, and at
  rest the first frame's. `x` and `y` are averaged over ±2 frames and `size` over ±3, within the shot
  (`perform.ts`, `place`). Dragging and zooming do nothing while it follows.
- `shot.ts --video 1` waits for the clip's frame before shooting; `bundle.ts --video
  public/cat-video.mp4` inlines it; `render.ts --video 1` renders the cat's square as followed;
  `sing_check.ts --video` measures the clip's time and the frames it shows against the sound's
  clock, every animation frame of the song.

| step | command | output |
|---|---|---|
| f1 | `bun tools/cattrace/perform_check.ts` | the bend's least Jacobian determinant in the neck, the throat's margin inside the cat and its clearance, every frame and half frame |
| f2 | `bun tools/cattrace/render.ts --bundle cat.html --out dir [--frames 0-665] [--yaw …]` | one PNG per video frame at i/30 s through `__catAt`, 540 CSS px at 2x |
| f3 | `bun tools/cattrace/perform_live.ts --bundle cat.html --out dir` | Play pressed headless; the live page at three song times beside the same times held |
| f4 | `$PY final.py …` | `perform-moments.png`, `camera-options.png`, encoded frames against the page, contact sheets |
| f5 | `sh tools/cattrace/final.sh [--keep]` | all of it, the encodes and `report/final/verify.txt`; deletes the frames unless `--keep` (about 4 minutes) |

The encode (in `final.sh`): libx264 high profile, level 4.2, yuv420p, CRF 12, preset slow, tune
animation, GOP 60, the sound copied, `+faststart`. The side by side reads the video from `frames/`
(its own timestamps have 3 uneven gaps) at exactly 30 fps and holds its last frame for the 666th.

## Files

- `common.py` paths, the still list and polyline helpers; `reference.py` the frames and stills.
- `regions.py` colour segmentation; `trace2d.py` tracing methods; `trace.py` the chosen trace;
  `check2d.py` its picture; `vec.py` raster to polyline.
- `whiskers.py` the right-hand whiskers, which the front still can't show.
- `depth_dav2.py` the depth maps; `lift.py` the canvas: silhouette, close-up and wide shot registered,
  Depth Anything's relief.
- `shell.py` the closed surface (slices, depth profile, relief, ear flaps) and the colour at a point.
- `export.py` the dense slices and the crisp lines lifted onto the shell (the throat's inputs).
- `wire.py` the wireframe the page draws, with the still's tone and colour per shell point.
- `chimera.ts` the CHIMERA checkout; `throat.ts` CHIMERA's throat into the cat; `sing_audio.py`,
  `sing_track.ts` the singing track; `sing_mouth.py` the mouth measured; `poses.py` the song as
  blendable poses.
- `motion_common.py`, `motion_track.py`, `motion_build.py`, `motion_shapes.py`, `motion_preview.py`
  the kitten's motion; `paw_track.py` its paws.
- `perform_check.ts`, `render.ts`, `perform_live.ts`, `final.py`, `final.sh` the performance's
  checks, renders, sheets and the videos.
- `shot.ts` headless shots of the page (the dev server, or `--base` another server such as the
  site), of a bundle, and frame times; `bundle.ts` the single file; `sing_check.ts` the headless
  Play check; `address_check.ts` drives the controls and checks the address after each step
  (`--url` a server of `dist/` or the site, `--bundle` the single file).

The page: `pnpm dev` at the repository root, then `http://127.0.0.1:5327/` and `/video`.

The controls' options (`src/cat/address.ts`, one entry each): `color=blue` (brown by default),
`throat=0` (on by default). A default is never written; a change replaces the address, a page change
pushes one, and other parameters are kept as written. The tools' parameters
(`src/cat/lines.ts`): `yaw`, `pitch`, `ortho=1`, `zoom`, `ppu`
(ortho px per unit), `at=x,y`, `only=`/`hide=` (groups: `rings`, `verticals`, `meridians`,
`profile`, `earwire`, `lids`, `ball`, `pupil`, `nose`, `mouth`, `muzzle`, `markings`, `highlights`,
`whiskers`, `throat`, `paws`), `still=1`, `data=placeholder`, `song=5.77` (the throat and the cat's
performance held at that time of the song, silent; `shot.ts --t`), `bar=0` (no controls), `thick=2` (every line and its glow twice as wide, for clips shown small). `hide=throat`
hides the throat's drawing whatever the switch says. The teeth and the open mouth's bold outline go with the `mouth` group.
