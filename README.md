# CHIMERA cat

https://smoove.tsx.md

A kitten from a short meme clip, traced into a wireframe of glowing lines, with the vocal tract of
[CHIMERA](https://github.com/jamesondh/chimera-vocal-synth), a voice synthesiser, drawn inside it.
Press Play: the clip's 22 seconds of sound play, the throat sings along as CHIMERA's would, and the
cat performs the kitten's mouth, eyes and head. Drag to turn it, scroll to zoom. The second page,
`/video`, shows the clip beside the cat, and the cat framed as the clip frames the kitten.

The same as videos, side by side and stacked:
[releases/tag/videos](https://github.com/nicu-chiciuc/chimera-cat/releases/tag/videos).

The address holds what is on screen: the page (`/` or `/video`), `color=blue` (brown by default) and
`throat=0` (on by default). Defaults are never written.

The page needs no engine. Everything it draws comes from data files in `src/cat/`, made once by the
tools in `tools/cattrace/`.

## Run it

Needs pnpm.

```sh
pnpm install
pnpm dev          # http://127.0.0.1:5327/
pnpm run build    # writes dist/: the page, its sound and the clip
```

## Make the data again

`tools/cattrace/README.md` describes every step. In short:

- The bulk inputs and outputs live outside the checkout, in the folder named by `CAT_DATA`. The
  only input is the clip, at `$CAT_DATA/video/cat.mp4`: `source-clip.mp4` in the
  [Videos release](https://github.com/nicu-chiciuc/chimera-cat/releases/tag/videos).
- The tracing pipeline is Python (`tools/cattrace/*.py`); some steps download models from Hugging
  Face.
- The throat and its song come from CHIMERA's own engine. Those two extractors load it from a
  CHIMERA checkout given with `--chimera <path>`: upstream at commit `9ce7771`, with
  `bun install && bun run wasm` done there.

  ```sh
  bun tools/cattrace/sing_track.ts --chimera ../chimera-vocal-synth
  bun tools/cattrace/throat.ts --chimera ../chimera-vocal-synth
  ```

- The video (`cat-sing.mp4` and a side-by-side with the clip) is rendered from the page by
  `CAT_DATA=… PY=… sh tools/cattrace/final.sh`, which needs Bun, ffmpeg and Chrome.

## Deploy

`alchemy.run.ts` is an [Alchemy](https://alchemy.run) stack with one Cloudflare Worker that serves
`dist/` as static assets. `.github/workflows/alchemy.yml` deploys `main` to production and each
pull request to its own preview. `public/_headers` sends `Cache-Control: no-transform`, so
Cloudflare does not inject its analytics beacon into the page, and serves the sound as `audio/mp4`.

## License

MIT. The page includes a few files of CHIMERA, copied unchanged in `vendor/chimera/` under
CHIMERA's MIT licence. See [LICENSE](LICENSE).
