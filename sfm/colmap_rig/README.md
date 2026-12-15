# colmap_rig

COLMAP rig SfM for the D455 (infra1 + infra2, optional colour). Needs COLMAP >= 3.12, using 4.2.0.dev0.

## run

```bash
./rig_pipeline.sh datasets/<scene>                  # tri camera, underwater
MODE=stereo ./rig_pipeline.sh datasets/<scene>      # infra pair only
MEDIUM=air ./rig_pipeline.sh datasets/<scene>       # in air, kalibr intrinsics fixed
MEDIUM=air REFINE_INTRINSICS=1 ./rig_pipeline.sh datasets/<scene>   # start from air, let BA refine
```

Output goes to `datasets/<scene>_<MODE>_<MEDIUM>/` (override with `WORK=`).
Stages: check, layout, water, sparse, dense, mesh. `FROM=` / `TO=` to pick, done stages are skipped.
If the sequence splits, dense and mesh use the biggest model.

Raw data layout: `infra1/ infra2/ color/ frames.csv`, infra 848x480 rect, colour 1280x720.

## pinax

```bash
MEDIUM=pinax PINAX_DIR=<folder with correctionMap_*.yaml and *_config.yaml> ./rig_pipeline.sh datasets/<scene>
MODE=stereo MEDIUM=pinax PINAX_DIR=... ./rig_pipeline.sh datasets/<scene>
```

Remaps with the LUTs, builds the rig config from the pinax configs, masks go into feature extraction and fusion.
Virtual intrinsics stay fixed. `REFINE_DISTORTION=1` lets BA soak up what pinax leaves, focal stays put.
`CLAHE=3` contrast-enhances the infra images at the remap, and writes an enhanced copy of the colour images
(`images_sfm/rgb`, CLAHE on L of LAB) that only sfm uses. Dense and mesh take their colours from the originals. On d4_shipwreck_2 left/right sift matches went
from ~0-5 to 100-250 on half of the sampled frames. Needs the layout and sparse stages redone.
Virtual cameras: infra f=684.535, colour f=1031.281, baseline 95.00 mm.
Colour extrinsic is the factory one moved to the virtual centres (d0_offset along the port normal), z ends up 9.2 mm.
The LUTs are not in this folder (70 MB), `pinax/` only has the configs and summaries.

## water removal

```bash
WATER=1 MEDIUM=pinax PINAX_DIR=... ./rig_pipeline.sh datasets/<scene>        # corrected colour for dense + mesh
WATER=sparse MEDIUM=pinax PINAX_DIR=... ./rig_pipeline.sh datasets/<scene>   # also for sfm
```

Needs pinax + tri. Stereo depth from the rectified infra pair gives the range per colour pixel, so this runs before sfm.
Model: `I = J exp(-beta_D z) + B_inf (1 - exp(-beta_B z))`, per channel, linear rgb, z in metres.
Backscatter from the darkest 1% per range bin, attenuation from the median signal per range bin.
Stereo depth is gated (texture, local consistency), holes are filled from the surrounding depth and from the
neighbouring frames, frames with no depth at all borrow from their neighbours. Every pixel gets corrected.
Output: `images_water/rgb`, `water/water_params.json`, `water/water_fit.png`, `water/range/` (16 bit, mm).
Range is smoothed over +-3 frames with motion compensation (`--temporal`), so holes that come and go don't flicker.
Assumes fixed exposure and ambient light. Look at water_fit.png before trusting the numbers.
The fit also runs on each half of the dive. If it prints `WARN the two halves disagree`, don't use the result:
a single pass over one surface breaks it. Known values can be passed with `--params`.

## files

- `rig_pipeline.sh` everything in order
- `check_frames.py` pairing, sizes, time gaps
- `make_rig_dataset.sh` images/{infra1,infra2,rgb}
- `run_colmap_rig.sh` extract, rig_configurator, match, mapper
- `model_report.py` sub-models, intrinsics, baseline check
- `dense_masks.py` masks for the undistorted images, used by fusion when `masks/` exists
- `recolor_from_rgb.py` sparse cloud coloured from rgb only
- `pinax_remap.py` apply the LUTs, write images/ and masks/
- `make_pinax_rig_config.py` pinax configs -> rig_config.json
- `water_correct.py` stereo range, fit the water, write corrected colour images (needs scipy)
- `clahe_rgb.py` enhanced colour copy for sfm
- `stereo_check.py` why stereo depth fails: contrast, row alignment, what each filter removes
- `kalibr_to_rig_config.py` camchain -> rig_config.json (`--focal-scale 1.333` for water init)
- `configs/` stereo/tristereo x air/water/pinax
- `calibration/` kalibr in-air camchains, 11 Nov
- `T_color_infra1_factory.txt` from rs-enumerate-devices

## notes

- baseline 94.88 mm (kalibr), colour extrinsic is factory
- water mode scale depends on the refined focal, check against something of known size
- run_colmap_rig.sh won't overwrite database.db
