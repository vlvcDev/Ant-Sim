# Ore Siege export quality

Ore Siege now defaults to a lossless RGB H.264 master in MP4 with lossless
ALAC audio. The renderer still draws at 540×960 and applies the existing
exact 2× nearest-neighbor enlargement to 1080×1920. No color subsampling or
lossy quantization is applied to the video. No lossy audio codec is used.

```sh
python render_reel.py --mode ore-siege --seed 12224669 --lossless --output master.mp4
```

For a review-only H.264/AAC clip, explicitly select `--preview-encode`.
The preview is not a lossless posting master.

Platform compatibility is not guaranteed: Meta's
[Reels publishing specifications](https://www.postman.com/meta/instagram/documentation/6yqw8pt/instagram-api)
list H.264 or HEVC video, AAC audio, and an upper video bitrate limit. The
RGB lossless H.264 profile and ALAC audio may be rejected. Do not claim that
a file is platform-compatible before testing; do not silently convert a
lossless master to lossy media to get an upload through. Instagram or a
scheduling service may independently re-encode uploaded material.

`test_reel_export_quality` verifies that the production encoding path decodes
back to the exact original RGB pixels (after reversing the exact 2× scale)
and original 16-bit PCM soundtrack samples.
