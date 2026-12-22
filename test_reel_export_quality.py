import shutil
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
        audio,video=reel_encoding_args(lossless=False)
        self.assertIn("aac",audio)
        self.assertIn("yuv420p",video)
        self.assertIn("19",video)
