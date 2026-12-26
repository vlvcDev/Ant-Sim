# Ore Siege export quality

Ore Siege defaults to a high-quality, phone-compatible H.264 High Profile
MP4: 1080×1920, 30 FPS, CRF 8, capped variable bitrate (20 Mbps maximum
VBV rate, 30 Mbps-sized buffer), BT.709 limited-range YUV 4:2:0, AAC
at 48 kHz. The original 540×960 art is enlarged exactly 2× using nearest
neighbor. The posting file is encoded once from the simulation's original
RGB pixels rather than a compressed review clip.

```sh
python render_reel.py --mode ore-siege --seed 12224669 --output master.mp4
```

For a review-only lower-quality H.264/AAC clip, explicitly select
`--preview-encode` (the previous CRF 19 settings). A size-limited chat
preview is not a posting master.

`--lossless` remains available for archival RGB/ALAC exports, with exact
round-trip pixel/audio tests. It is not a compatible posting master:
the previous lossless H.264 RGB file appeared green on the owner's phone.
Meta's [Reels publishing specifications](https://www.postman.com/meta/instagram/documentation/6yqw8pt/instagram-api)
also list AAC audio rather than ALAC. Instagram may independently re-encode
uploaded material.

`test_reel_export_quality` verifies the archival mode round-trips exactly
and checks that the default file uses ordinary H.264 High Profile, correct
BT.709 metadata and near-original sample colors.
