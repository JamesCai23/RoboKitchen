"""Fixed mast RGB with optional co-registered, simulated surface temperature."""

import math
from types import SimpleNamespace

import cv2
import numpy as np
import omni.replicator.core as rep

from robokitchen.harness.sensors import microphone, surface_map, thermal_preview

from .live import H, W, encode_frame


class RobotCamera:
    def __init__(self, kitchen, thermal):
        self.env = kitchen
        self.mount()
        kitchen.fov = 82
        self.focal = W * 0.5 / math.tan(math.radians(kitchen.fov / 2))
        self.ann = []
        if thermal:
            for key in ("distance_to_image_plane", "instance_id_segmentation"):
                sensor = rep.AnnotatorRegistry.get_annotator(key)
                sensor.attach(kitchen.rp)
                self.ann.append(sensor)
        for i in range(3):
            kitchen.rgb_frame(wait=True)

    def mount(self):
        k = self.env
        p, r = k.base_pose()
        k.eye = p + r @ np.array([0.16, -0.042, 1.64])
        k.yaw = math.pi / 2 - math.atan2(r[1, 0], r[0, 0]) - 0.209203673
        k.pitch = -0.84

    def close(self):
        for sensor in self.ann:
            sensor.detach(self.env.rp)
        self.ann.clear()

    def capture(self, root, index, t):
        k = self.env
        self.mount()
        frame = k.rgb_frame(wait=True)
        if frame is None:
            raise RuntimeError("RGB readback failed")
        prefix = f"frames/{index:05d}"
        rgb = prefix + ".jpg"
        (root / rgb).write_bytes(encode_frame(frame))
        p, r = k.base_pose()
        pose = np.eye(4)
        right, up, forward = k.basis()
        pose[:3, :3] = r.T @ np.column_stack([right, -up, forward])
        pose[:3, 3] = r.T @ (k.eye - p)
        obs = {
            "time_s": t,
            "rgb": rgb,
            "width": W,
            "height": H,
            "fx": self.focal,
            "fy": self.focal,
            "cx": W / 2,
            "cy": H / 2,
            "optical_to_base": pose.tolist(),
            "audio": k.microphone.capture(root, prefix, t)
            if k.microphone is not None
            else microphone(t),
        }
        if self.ann:
            depth, seg = (a.get_data() for a in self.ann)
            fields = [
                ("/World/" + name, *k.read(name), pan)
                for name, pan in k.live.pans.items()
            ]
            if k.food:
                for name, obj in k.food.pieces.items():
                    if name in k.food.pending:
                        continue
                    b = obj.tissue
                    grid = SimpleNamespace(
                        xyz=b.xyz + b.patch.u - obj.center, T=b.v.T, h=2 * b.v.pitch
                    )
                    fields.append(("/World/" + name, *k.read(name), grid))
            # Private coverage diagnostic. Never include object identities in obs.
            self.visible_samples = {}
            heat = surface_map(
                depth,
                seg["data"],
                seg["info"]["idToLabels"],
                (k.eye, k.basis(), self.focal),
                fields,
                sample_counts=self.visible_samples,
            )
            raw = prefix + "-thermal.png"
            preview = prefix + "-preview.png"
            for filename, array in (
                (raw, heat),
                (preview, thermal_preview(heat)[:, :, ::-1]),
            ):
                if not cv2.imwrite(str(root / filename), array):
                    raise OSError("Sensor file write failed")
            obs["thermal"] = {
                "path": raw,
                "preview": preview,
                "scale_K": 0.01,
                "invalid": 0,
                "stride": 4,
                "valid_pixels": int(np.count_nonzero(heat)),
                "time_s": t,
            }
        return obs
