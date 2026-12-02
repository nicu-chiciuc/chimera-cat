#!/bin/sh
# The cat performing the kitten's own motion, rendered to video for posting.
# Into $CAT_DATA/report/final/: cat.html (the bundle, with the sound), perform-moments.png,
# camera-options.png, perform-check.txt (the throat stays inside the bent cat), cat-sing.mp4,
# cat-sing-side-by-side.mp4, verify.txt (counts, durations, the sound, encoded frames against fresh
# page renders) and the contact sheets. The frames are rendered into $CAT_DATA/work/final.noindex
# and deleted at the end (`--keep` keeps them). Needs bun, ffmpeg, Chrome and PY (the venv's python).
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${CAT_DATA:?set CAT_DATA to the folder of the bulk inputs}
R=$DATA/report/final
W=$DATA/work/final.noindex
VIDEO=$DATA/video/cat.mp4
FRAMES=$DATA/frames
AUDIO=$ROOT/public/cat-audio.m4a
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1
# the camera: a slight turn to the viewer's left, so the face and the throat both read, and the
# head's big turn (nose to the viewer's left) comes towards it; all renders here in the blue look
CAM="--yaw -20 --pitch 6 --zoom 1.8 --at 0,-2.0 --color blue"
# H.264 for X: high profile, yuv420p, AAC copied, moov first. CRF 12 keeps the thin lines clean (RESULT.md)
X264="-c:v libx264 -profile:v high -level:v 4.2 -pix_fmt yuv420p -preset slow -crf 12 -tune animation -g 60 -bf 2 -movflags +faststart"
mkdir -p "$R" "$W"
cd "$ROOT"

bun run typecheck
bun tools/cattrace/bundle.ts --out "$R/cat.html" --audio "$AUDIO"
bun tools/cattrace/perform_check.ts --out "$W/perform-check.json" | tee "$R/perform-check.txt"

# the 16 moments, from the front, throat hidden, no sway: the face and the pose against the video
M=$(cd tools/cattrace && "$PY" final.py --moments)
bun tools/cattrace/render.ts --bundle "$R/cat.html" --out "$W/moments" --name m --frames "$M" --yaw 0 --pitch 0 --zoom 2.4 --at 0,-0.8 --color blue --hide throat --sway 0 --size 400 --scale 1
(cd tools/cattrace && "$PY" final.py perform "$W/moments")

# the cameras tried, at six song moments
C=26,129,236,468,564,593
bun tools/cattrace/render.ts --bundle "$R/cat.html" --out "$W/cam" --name front- --frames $C --yaw 0 --pitch 0 --zoom 1.8 --at 0,-2.0 --color blue --size 540 --scale 1
bun tools/cattrace/render.ts --bundle "$R/cat.html" --out "$W/cam" --name slight- --frames $C $CAM --size 540 --scale 1
bun tools/cattrace/render.ts --bundle "$R/cat.html" --out "$W/cam" --name tq- --frames $C --yaw -38 --pitch 10 --zoom 1.8 --at 0,-2.0 --color blue --size 540 --scale 1
(cd tools/cattrace && "$PY" final.py cameras "$W/cam" "front:yaw 0 pitch 0,slight:yaw -20 pitch 6 (chosen),tq:yaw -38 pitch 10" $C)

# every frame, 540 CSS px at 2x = 1080 px
bun tools/cattrace/render.ts --bundle "$R/cat.html" --out "$W/frames" --name f $CAM

ffmpeg -v error -y -framerate 30 -i "$W/frames/f%04d.png" -i "$AUDIO" -map 0:v -map 1:a -r 30 $X264 -c:a copy "$R/cat-sing.mp4"
# the video's 665 frames (frames/, decoded from it; its own timestamps have 3 uneven gaps), at
# exactly 30 fps as the track counts them, holding the last one for the 666th as the track does
ffmpeg -v error -y -framerate 30 -i "$FRAMES/f%04d.png" -framerate 30 -i "$W/frames/f%04d.png" -i "$AUDIO" \
  -filter_complex "[0:v]tpad=stop_mode=clone:stop=1,scale=1080:1080:flags=lanczos,setsar=1[a];[1:v]setsar=1[b];[a][b]hstack=2,scale=1920:960:flags=lanczos[v]" \
  -map "[v]" -map 2:a $X264 -c:a copy "$R/cat-sing-side-by-side.mp4"

# checks: counts, durations, the sound, and encoded frames against a fresh render of the page
K=0,129,236,468,564
bun tools/cattrace/render.ts --bundle "$R/cat.html" --out "$W/check" --name c --frames $K $CAM
{
  for f in "$VIDEO" "$R/cat-sing.mp4" "$R/cat-sing-side-by-side.mp4"; do
    echo "== $f ($(stat -f %z "$f") bytes)"
    ffprobe -v error -count_frames -show_entries format=duration,bit_rate:stream=codec_name,profile,level,pix_fmt,width,height,r_frame_rate,nb_read_frames,duration,bit_rate -of compact "$f"
    printf "sound packets "
    ffmpeg -v error -i "$f" -map 0:a -c copy -f md5 -
  done
  echo "== the source sound $AUDIO"
  printf "sound packets "
  ffmpeg -v error -i "$AUDIO" -map 0:a -c copy -f md5 -
  echo "== moov before mdat (faststart)"
  for f in "$R/cat-sing.mp4" "$R/cat-sing-side-by-side.mp4"; do
    "$PY" -c "import sys; b=open(sys.argv[1],'rb').read(1<<16); print(sys.argv[1], 'moov first' if 0 <= b.find(b'moov') < (b.find(b'mdat') if b.find(b'mdat') >= 0 else 1 << 20) else 'moov NOT first')" "$f"
  done
  echo "== cat-sing.mp4 frames against the page"
  (cd tools/cattrace && "$PY" final.py check "$R/cat-sing.mp4" "$W/check" c 0 $K)
  echo "== cat-sing-side-by-side.mp4 right half against the page (scaled to 960)"
  (cd tools/cattrace && "$PY" final.py check "$R/cat-sing-side-by-side.mp4" "$W/check" c 960 $K)
  echo "== cat-sing-side-by-side.mp4 left half against the video's own frames"
  (cd tools/cattrace && "$PY" final.py left "$R/cat-sing-side-by-side.mp4" $K,665)
  echo "== video timestamps: every step 1/30 s"
  for f in "$R/cat-sing.mp4" "$R/cat-sing-side-by-side.mp4"; do
    ffprobe -v error -select_streams v -show_entries packet=pts_time -of csv=p=0 "$f" | sort -n |
      awk -v f="$f" 'NR > 1 { d = $1 - p; if (d < 0.0333 || d > 0.0334) bad++ } { p = $1 } END { print f ": " NR " frames, " bad + 0 " uneven steps, last at " p " s" }'
  done
  echo "== the render is repeatable: the full run's frames against the fresh ones"
  "$PY" -c "
import sys, cv2, numpy as np
for f in sys.argv[2].split(','):
    a = cv2.imread(f'{sys.argv[1]}/frames/f{int(f):04d}.png'); b = cv2.imread(f'{sys.argv[1]}/check/c{int(f):04d}.png')
    print(f'frame {f}: {int((a != b).any(2).sum())} pixels differ')" "$W" $K
} | tee "$R/verify.txt"
(cd tools/cattrace && "$PY" final.py sheet "$R/cat-sing.mp4" "$R/final-sheet.png" && "$PY" final.py sheet "$R/cat-sing-side-by-side.mp4" "$R/final-sheet-side-by-side.png")

# Play pressed on the bundle: the live page at three song times, over the same times held still
bun tools/cattrace/perform_live.ts --bundle "$R/cat.html" --out "$W/live" | tee "$R/live.txt"
ffmpeg -v error -y -i "$W/live/live-4.3.png" -i "$W/live/live-7.87.png" -i "$W/live/live-18.8.png" -i "$W/live/held-4.3.png" -i "$W/live/held-7.87.png" -i "$W/live/held-18.8.png" \
  -filter_complex "[0][1][2]hstack=3[a];[3][4][5]hstack=3[b];[a][b]vstack" "$R/live-sing.png"

[ "${1:-}" = "--keep" ] || rm -r "$W/frames" "$W/check" "$W/cam" "$W/moments" "$W/live"
