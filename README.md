# CHRISTMAS.ASCII

**Real-time 3D procedural ASCII Christmas tree engine built with Python, NumPy, and Pygame.**

Built by [ryo-builds](https://github.com/ryo-builds)

```text
                             \  |  /
                           -- * # @ # * --
                             /  |  \
                                ^
                               x%x
                             .^vx%v^.
                            .~-=#@=-~.
                          .;^vx%oO0%xv^;.
                        .,:;^v+*%&W%*+v^;:,.
                      .~-=#@=-~^vx%&W%xv^~-=#@
                    .,:;^vx%oO0%&W#W&%0Oo%xv^;:,.
                  .;^vx+*%&W#W&%~-=#@=-~%&W#W&%*+xv^;.
                            |#|   |#|
                     [=X%]  |H|   |H|  [+X#]
       ..--==..--==..--==..--==..--==..--==..--==..--==..

          christmas.ascii // ryo-builds · 88x72 · 30 fps
```

---

## Overview

`christmas_tree.py` synthesizes, projects, occludes, shades, and rasterizes a ~60,000-point 3D Christmas scene onto an `88 x 72` monospace grid at 30 FPS — without OpenGL, shaders, or C extensions.

From a bare rotating perspective floor plane under drifting snow, the scene constructs itself upward in eight timed stages: bark-streaked trunk, drooping spruce whorls behind a white scan-wave flash, catenary golden tinsel swags, glossy specular ornaments, 170 individually igniting branch-tip fairy lights, wrapped 3D presents with ribbons and bows, an igniting Star of Bethlehem topper, and a typewriter Christmas greeting paired with cycling scripture verses.

### Technical Highlights

- **64-Bit Packed Atomic Z-Buffer:** Packs quantized camera-space depth and point indices into a single `uint64` key (`(depth_q << 32) | idx`) and resolves visibility across all `6,336` character cells in one vectorized `np.minimum.at` pass.
- **Deferred Cell Shading:** Evaluates Blinn-Phong normals, specular pinpoints, scan-wave flashes, and light breathing exclusively on the ~3,500 winning frontmost cells rather than the full 3D point cloud.
- **Material-Aware ASCII Ramps:** Maps eight distinct surface materials (`needle`, `snow`, `trunk`, `garland`, `ball`, `light`, `gift`, `floor`) onto dedicated 12-level glyph lookup tables.
- **Quantized Glyph Cache & Selective Bloom:** Pre-renders ASCII glyphs `33..126` once, caches tinted surfaces in a `24 x 24 x 24` RGB key space, batch-blits every active character in one `Surface.fblits()` call, and composites a downsampled additive glow pass strictly over emissive elements so the `#000000` void stays pure black.
- **Built-In MP4 Recorder:** Passing `--record` pipes raw RGB24 frames directly into `ffmpeg` (`libx264`, CRF 18) for a clean 36-second video export.

---

## Rendering Pipeline

```mermaid
flowchart LR
    subgraph BUILD["Startup Scene Synthesis (build)"]
        PRNG["NumPy PCG64 (Seed 7)"] --> CLOUD["~60k 3D Points Sorted by Birth Time t0"]
        CLOUD --> ATTRS["Positions, Normals, Albedo, Material ID, Spring Centers"]
    end

    subgraph FRAME["Per-Frame Vectorized Pass (render)"]
        ATTRS --> SLICE["Active Prefix Slice via np.searchsorted(t0, t)"]
        SLICE --> SPRING["Overshoot Pop-In Spring + Camera Yaw/Pitch Projection"]
        SPRING --> ZBUF["64-Bit Packed Z-Buffer (np.minimum.at)"]
        ZBUF --> SHADE["Deferred Shading on ~3,500 Winning Cells + RAMP_LUT"]
        SHADE --> OVERLAY["Vectorized 5-Point Star + Typewriter Text Layers"]
    end

    subgraph RASTER["Pygame Blit & Bloom (Renderer.draw)"]
        OVERLAY --> CACHE["24^3 Quantized RGB Glyph Cache + Surface.fblits"]
        OVERLAY --> BLOOM["Half-Res Smoothscale Additive Emissive Bloom"]
        CACHE --> OUT["Pure #000000 Frame + Telemetry HUD / FFmpeg Pipe"]
        BLOOM --> OUT
    end
```

---

## Choreography Timeline

| Time Window | Stage | Visual Behavior |
| :--- | :--- | :--- |
| `0.0s+` | **Sky, Snow & Floor** | 170 twinkling background stars, 360-flake 3D parallax snowfield, and rotating perspective ground plane |
| `0.9s – 5.6s` | **Trunk & Spruce Whorls** | Striated trunk, dark inner occlusion cone, and 24 whorls of drooping branches with frosted tips and rising white build flash |
| `5.7s – 8.1s` | **Golden Garland** | Three jittered tinsel strands spiraling `3.6` turns up the canopy in drooping swags |
| `7.2s – 9.5s` | **Glossy Baubles** | 36 red and gold Fibonacci spheres popping onto boughs with an overshoot spring and `^14` specular highlight |
| `8.0s – 11.4s` | **Fairy Lights** | 170 warm branch-tip bulbs igniting one by one and pulsing softly out of phase |
| `10.2s – 12.1s` | **Wrapped 3D Presents** | Six rotated gift boxes around the trunk with area-sampled faces, crossed ribbons, and dual-loop bows |
| `12.3s` | **Star Topper** | Five-pointed golden-ratio star igniting white-hot with eight directional flash rays (`-/|\`) |
| `13.5s & 17.5s+` | **Greeting & Verses** | Shimmering `M E R R Y   C H R I S T M A S   2 0 2 6` banner followed by cycling typewriter verses |

### Material ASCII Ramps

| Material | Dark-to-Bright Ramp | Role |
| :--- | :--- | :--- |
| `needle` | `` .,:;^vx%&W#`` | Spruce boughs and inner foliage cone |
| `snow` | `` .:+*#`` | Frosted upper branch tips |
| `trunk` | `` .:\|#H`` | Vertical bark streaks |
| `garland` | `` .~-=#@`` | Spiraling golden tinsel swags |
| `ball` | `` .:oO0@`` | Specular spherical ornaments |
| `light` | `` .+*o@`` | Emissive branch-tip fairy bulbs |
| `gift` | `` .:-+=X%#`` | Wrapped boxes, ribbons, and bows |
| `floor` | `` ..--==`` | Perspective ground horizon |

---

## Setup & Usage

### 1. Prerequisites

- **Python 3.9+** (uses `np.broadcast_shapes` and `pygame.Surface.fblits` from `pygame >= 2.5` / `pygame-ce`)
- **FFmpeg** *(optional — only needed if exporting video via `--record`)*

### 2. Clone & Install Dependencies

```bash
git clone https://github.com/ryo-builds/ascii-christmas-tree.git
cd ascii-christmas-tree
pip install -r requirements.txt
```

### 3. Run Interactive Window

```bash
python christmas_tree.py
```

The window automatically scales character cell height (`9px` to `14px`) to fit your monitor resolution cleanly.

### 4. Export 36-Second MP4 Video (Optional)

Ensure `ffmpeg` is available on your `PATH`, then run:

```bash
python christmas_tree.py --record
```

Writes `christmas_tree.mp4` (`H.264`, `yuv420p`, `30 FPS`, `CRF 18`) to the working directory. Press `Esc` at any point to stop recording early and finalize the file cleanly.

---

## Keyboard Controls

| Key | Action |
| :--- | :--- |
| `Space` | Pause or resume rotation and timeline progression |
| `R` | Reset timeline to `0.00s` and replay the full build sequence |
| `V` | Cycle immediately to the next scripture verse |
| `S` | Save a numbered PNG snapshot (`christmas_tree_01.png`, `christmas_tree_02.png`, ...) |
| `Esc` | Quit application (or finalize MP4 early during `--record`) |

---

## Customization

All scene constants live near the top of `christmas_tree.py`:

- **Grid & Window Dimensions:** Adjust `COLS, ROWS = 88, 72`, `CW, CH = 9, 14`, or `FPS = 30`.
- **Camera Framing:** Tune `CAM_D` (distance), `PITCH` (elevation angle), or `FOV` (projection scale).
- **Stage Timings:** Edit `T_GROW`, `T_GARLAND`, `T_BALLS`, `T_LIGHTS`, `T_GIFTS`, `T_STAR`, `T_MSG`, and `T_VERSE`.
- **Greeting & Verses:** Modify `MESSAGE` and the `VERSES` list (`(quote, reference)` tuples) to display custom text.
- **Recording Duration:** Change `secs = 36.0` inside `main()` under `if record:`.

---

## License

Released under the [MIT License](./LICENSE). Created by [ryo-builds](https://github.com/ryo-builds).
