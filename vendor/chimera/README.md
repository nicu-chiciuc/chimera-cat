# CHIMERA files, copied unchanged

These files come from [CHIMERA](https://github.com/jamesondh/chimera-vocal-synth) by Jameson Hodge,
at commit `9ce7771455630d616f29a4aa5cf1e152643ddb75`. They are MIT licensed; see `LICENSE` here,
CHIMERA's own licence file.

Each file keeps its path from CHIMERA's `src/` folder, so their imports of each other still work.
Nothing in this folder has been edited.

| file | used by |
|---|---|
| `ui/render/beams3d.ts` | the page: the glowing lines of the cat and the throat |
| `ui/render/vector.ts` | the page: the glow over the frame |
| `ui/colors.ts` | the page: the palette; needed by the two files above |
| `wasm/types.ts`, `worklet/protocol.ts`, `ui/creatureVisuals.ts` | types only: `src/cat/sing.ts` and the extractors in `tools/cattrace/` |

The page uses no CHIMERA font or other asset. The extractors that need the whole engine
(`tools/cattrace/throat.ts`, `tools/cattrace/sing_track.ts`) do not use these copies at run time.
They load CHIMERA's modules from a checkout given with `--chimera` (see `tools/cattrace/chimera.ts`).
