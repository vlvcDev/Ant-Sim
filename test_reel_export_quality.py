import shutil
import json
import subprocess
import tempfile
from pathlib import Path
import unittest
import wave

from render_reel import reel_encoding_args


@unittest.skipUnless(shutil.which("ffmpeg"),"requires FFmpeg")
class ExportQualityTests(unittest.TestCase):
    def test_lossless_export_round_trip_pixels_and_samples(self):
        # Arbitrary RGB values ensure no hidden YUV conversion or subsampling.
        width,height=540,960
        rgb=bytes((i*53+i//71)%256 for i in range(width*height*3))
        pcm=bytes((i*17)%256 for i in range(44100*2//30))
        with tempfile.TemporaryDirectory() as temp:
            wav=Path(temp,"audio.wav")
            mp4=Path(temp,"master.mp4")
            with wave.open(str(wav),"wb") as f:
                f.setparams((1,2,44100,0,"NONE","not compressed"))
                f.writeframes(pcm)
            audio,video=reel_encoding_args(lossless=True)
            subprocess.run(["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24",
                            "-video_size",f"{width}x{height}","-framerate","30","-i","pipe:0",
                            "-i",str(wav),*audio,*video,str(mp4)],
                           input=rgb,check=True)
            pixels=subprocess.check_output(["ffmpeg","-v","error","-i",str(mp4),"-map","0:v",
                                            "-vf","scale=540:960:flags=neighbor","-pix_fmt","rgb24",
                                            "-f","rawvideo","pipe:1"])
            samples=subprocess.check_output(["ffmpeg","-v","error","-i",str(mp4),"-map","0:a",
                                             "-f","s16le","-c:a","pcm_s16le","pipe:1"])
            self.assertEqual(pixels,rgb)
            self.assertEqual(samples,pcm)

    def test_regular_preview_is_explicitly_lossy(self):
        audio,video=reel_encoding_args(preview=True)
        self.assertIn("aac",audio)
        self.assertIn("yuv420p",video)
        self.assertIn("19",video)

    def test_default_export_has_correct_colors_and_compatible_profile(self):
        width,height=540,960
        # Six large swatches: neutral gray plus saturated colony dyes.
        swatches=[(128,128,128),(255,94,110),(83,237,177),(61,183,255),
                  (252,201,74),(77,36,110)]
        rgb=b"".join(bytes(c)*(width*height//6) for c in swatches)
        with tempfile.TemporaryDirectory() as temp:
            mp4=Path(temp,"hq.mp4")
            _,video=reel_encoding_args()
            subprocess.run(["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24",
                            "-video_size",f"{width}x{height}","-framerate","30","-i","pipe:0",
                            *video,str(mp4)],input=rgb,check=True)
            meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
                           "-show_entries","stream=profile,pix_fmt,color_space,color_range,color_primaries,color_transfer",
                           "-of","json",str(mp4)]))["streams"][0]
            self.assertEqual(meta["profile"],"High")
            self.assertEqual(meta["pix_fmt"],"yuv420p")
            self.assertEqual(meta["color_space"],"bt709")
            self.assertEqual(meta["color_range"],"tv")
            self.assertEqual(meta["color_primaries"],"bt709")
            self.assertEqual(meta["color_transfer"],"bt709")
            actual=subprocess.check_output(["ffmpeg","-v","error","-i",str(mp4),
                         "-vf","scale=540:960:flags=neighbor","-pix_fmt","rgb24",
                         "-f","rawvideo","pipe:1"])
            for i,c in enumerate(swatches):
                offset=((height//6*i+height//12)*width+width//2)*3
                self.assertTrue(all(abs(a-b)<=4 for a,b in zip(actual[offset:offset+3],c)),
                                (c,tuple(actual[offset:offset+3])))
