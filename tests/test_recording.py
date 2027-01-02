"""End-to-end CPU tests using generated sensor signals and a real FFmpeg process."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robokitchen.runtime.recording import Recording, read_temperature, verify


FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
TIMES = [0, 2, 4, 5, 7, 9, 10, 11, 12, *range(14, 49, 2)]


def state(t):
    arm = dict(position=[0, 0.1, 0.2], quaternion_wxyz=[1, 0, 0, 0])
    return dict(joint_positions=np.full(20, t * 0.001), lift_m=0.123, base_xy_yaw=[0, 0, 0],
                end_effectors=dict(left=arm, right=arm))


def stereo(t):
    phase = 2 * np.pi * (np.arange(2400) + (t - 1) * 2400) / 48000
    return (np.sin(phase[:, None] * np.array([400, 900])) * 12000).astype(np.int16)


def planes(t):
    rgb = np.empty((648, 1152, 3), np.uint8)
    rgb[:] = [100 + 2 * t, 25, 11]
    heat = np.full((162, 288), 29315 + t, np.uint16)
    heat[0, 0] = 0
    heat[-1, -1] = 65535
    if t == 7:
        heat.fill(0)
    return rgb, heat


def frame(rec, tick, index, *, corrupt=False):
    rgb, heat = planes(tick)
    metadata = dict(tick=tick, native_counts=[100 + index] * 4,
                    request_ns=1000000 * tick, rendered_ns=1000000 * tick + 1,
                    delivered_ns=1000000 * tick + 2, valid=int(np.count_nonzero(heat)),
                    minimum_cK=29315 + tick if tick != 7 else 0, maximum_cK=int(heat.max()))
    if tick == 7:
        metadata["coverage"] = dict(state="outside_thermal_support", tick=tick, registered_hits=0)
    if corrupt:
        metadata["delivered_ns"] = 0
    rec.frame(tick, rgb, heat, metadata)
    # A simulator can reuse all of these buffers immediately.
    rgb.fill(0)
    heat.fill(0)
    metadata["native_counts"].clear()


def drive(rec, t):
    q = state(t)
    action = [t / 100] * 20 if 0 < t <= 23 else None
    samples = stereo(t) if t else None
    rec.tick(t, q, action, samples, settle=t > 29)
    q["joint_positions"].fill(1000)
    if action:
        action.clear()
    if t:
        samples.fill(0)


def generate(root, *, ffmpeg=FFMPEG, times=TIMES, last=49):
    rec = Recording(root, ffmpeg=ffmpeg, metadata={"release_s": 1.0})
    for t in range(last + 1):
        if t in times and t % 2 == 0 and t:
            frame(rec, t, times.index(t))
        drive(rec, t)
        if t in times and (t % 2 or not t):
            frame(rec, t, times.index(t))
    return rec


class RecordingTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def rows(self, name):
        return list(map(json.loads, (self.root / name).read_text().splitlines()))

    def decode(self, *args):
        return subprocess.check_output([FFMPEG, "-v", "error", "-i", str(self.root / "recording.mp4"),
                                        *args, "pipe:1"])

    def test_native_times_audio_release_and_mutable_buffers(self):
        rec = generate(self.root)
        report = rec.close(final_tick=49, completed=True, rtf=0.51)
        self.assertTrue(report["complete"], report)
        self.assertIs(rec.close(final_tick=49), report)
        self.assertEqual(report["settle_ticks"], 20)
        self.assertEqual(report["rtf"], 0.51)
        self.assertEqual(report["zero_coverage_frames"], 1)
        self.assertEqual(report["movie"]["frames"], len(TIMES))
        verified = verify(self.root, ffmpeg=FFMPEG)
        self.assertTrue(verified["valid"], verified)
        frames = self.rows("frames.jsonl")
        self.assertEqual([r["pts"] for r in frames], TIMES)
        for entry in frames:
            _, heat = planes(entry["tick"])
            np.testing.assert_array_equal(read_temperature(self.root, entry), heat)
        empty = frames[TIMES.index(7)]["exposure"]
        self.assertEqual(empty["coverage"]["state"], "outside_thermal_support")
        ticks = self.rows("ticks.jsonl")
        self.assertEqual(len(ticks), 50)
        self.assertIsNone(ticks[0]["action"])
        self.assertEqual(ticks[2]["action"], [0.02] * 20)
        self.assertEqual(ticks[2]["state"]["joint_positions"], [0.002] * 20)
        self.assertTrue(all(t["action"] is None and t["settle"] for t in ticks[-20:]))
        pcm = np.fromfile(self.root / "audio.s16le", "<i2").reshape(49, 2400, 2)
        for t, samples in enumerate(pcm, 1):
            np.testing.assert_array_equal(samples, stereo(t))
        # Check channel order after AAC decoding, independent of the lossless sidecar.
        wave = self.decode("-vn", "-f", "s16le", "-acodec", "pcm_s16le")
        sound = np.frombuffer(wave, "<i2").reshape(-1, 2)
        self.assertGreaterEqual(len(sound), 49 * 2400 - 1024)
        peaks = np.abs(np.fft.rfft(sound[:48000], axis=0)).argmax(axis=0)
        np.testing.assert_array_equal(peaks, [400, 900])
        image = self.decode("-an", "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo")
        pixels = np.frombuffer(image, np.uint8).reshape(648, 1152, 3)
        np.testing.assert_allclose(pixels[100, 100], [100, 25, 11], atol=5)

    def test_partial_run_keeps_playable_prefix_and_reports_the_gap(self):
        rec = generate(self.root, times=[0, 2, 5, 6, 8], last=8)
        report = rec.close(final_tick=8, completed=False, error="stopped")
        self.assertFalse(report["complete"])
        self.assertEqual(report["frames"], 5)
        self.assertEqual(report["movie"]["frames"], 5)
        self.assertIn("exposure gap", self.rows("issues.jsonl")[0]["reason"])
        self.assertFalse(verify(self.root, ffmpeg=FFMPEG)["valid"])
        self.assertEqual(self.rows("ticks.jsonl")[-1]["tick"], 8)

    def test_missing_requested_tail_exposure_and_short_release(self):
        rec = generate(self.root, last=48, times=TIMES[:-1] + [47])
        report = rec.close(final_tick=48, expected_frames=len(TIMES) + 1)
        self.assertFalse(report["complete"])
        self.assertEqual(report["settle_ticks"], 19)
        reasons = [r["reason"] for r in self.rows("issues.jsonl")]
        self.assertIn("incomplete final release", reasons)
        self.assertIn(f"expected {len(TIMES) + 1} source exposures", reasons)

    def test_extra_exposure_lost_despite_valid_spacing(self):
        rec = Recording(self.root, ffmpeg=FFMPEG)
        for t in range(5):
            drive(rec, t)
            if t % 2 == 0:
                frame(rec, t, t // 2 + int(t >= 2))
        report = rec.close(final_tick=4)
        self.assertFalse(report["complete"])
        self.assertEqual(report["max_frame_gap"], 2)
        self.assertIn("sensor counters", report["issues"][0]["reason"])

    def test_no_synthesis_when_audio_or_measurements_are_missing(self):
        rec = Recording(self.root, ffmpeg=FFMPEG)
        drive(rec, 0)
        frame(rec, 0, 0)
        rec.tick(1, state(1), None, np.ones((2399, 2), np.int16))
        q = state(2)
        q["joint_positions"][2] = np.nan
        rec.tick(2, q, None, stereo(2))
        drive(rec, 3)
        frame(rec, 3, 1)
        report = rec.close(final_tick=3)
        self.assertFalse(report["complete"])
        self.assertEqual([r["tick"] for r in self.rows("ticks.jsonl")], [0, 3])
        self.assertEqual((self.root / "audio.s16le").read_bytes(), stereo(3).tobytes())

    def test_calls_after_close_or_over_existing_evidence_are_rejected(self):
        rec = generate(self.root, last=2)
        rec.close(final_tick=2)
        with self.assertRaises(RuntimeError):
            drive(rec, 3)
        with self.assertRaises(ValueError):
            Recording(self.root, ffmpeg=FFMPEG)

    def test_stale_frames_bad_metadata_and_missing_tail(self):
        rec = Recording(self.root, ffmpeg=FFMPEG)
        for t in range(5):
            drive(rec, t)
        frame(rec, 0, 0)
        frame(rec, 0, 1)
        frame(rec, 2, 2, corrupt=True)
        report = rec.close(final_tick=4)
        self.assertFalse(report["complete"])
        self.assertEqual(len(self.rows("frames.jsonl")), 2)
        self.assertGreaterEqual(report["issue_count"], 3)

    def test_missing_encoder_preserves_raw_streams(self):
        report = generate(self.root, last=4, ffmpeg=str(self.root / "absent")).close(final_tick=4)
        self.assertFalse(report["complete"])
        self.assertEqual(report["samples_per_channel"], 9600)
        self.assertEqual(report["frames"], 3)
        self.assertTrue((self.root / "temperature.bin").stat().st_size)

    def test_changes_to_any_stream_are_detected(self):
        report = generate(self.root).close(final_tick=49)
        self.assertTrue(report["complete"], report)
        for file in ("ticks.jsonl", "frames.jsonl", "audio.s16le", "temperature.bin", "recording.mp4"):
            with self.subTest(file=file):
                path = self.root / file
                data = path.read_bytes()
                i = len(data) // 2
                path.write_bytes(data[:i] + bytes([data[i] ^ 1]) + data[i + 1:])
                self.assertFalse(verify(self.root, ffmpeg=FFMPEG)["valid"])
                path.write_bytes(data)


if __name__ == "__main__":
    unittest.main()
