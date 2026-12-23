"""Show appliance actions at 5 Hz and sample the long drain every 4 s."""

import csv


class Capture:
    def __init__(self, env, out, spec):
        self.hz = spec["control_hz"]
        self.end = spec["robot_api_call_limit"]
        self.env = env
        self.dest = out / "frames"
        self.dest.mkdir(exist_ok=True)
        self.index = out / "edit.csv"
        self.count = 0

    def record(self, step):
        if step > 60 and step % 20 and step != self.end:
            return
        import cv2
        import numpy as np

        views = {0: "stove", 9: "sink", 18: "fridge", 40: "sink", self.end - 5: "room"}
        if step in views:
            self.env.camera(views[step])
            for _ in range(3):
                self.env.frame()
        frame = self.env.frame()
        if not frame:
            raise RuntimeError("Missing cleanup frame")
        image = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
        r = self.env.live.stats
        status = (
            f"{step / self.hz:05.1f} s    Burners {sum(r['burners_W']):.0f} W    "
            f"Tap {r['flow_ml_s']:.1f} mL/s    Basin {r['volume_ml']:.1f} mL    "
            f"Drained {r['drained_ml']:.1f} mL"
        )
        if step > 60:
            status += "    20x"
        image = cv2.copyMakeBorder(
            image, 0, 50, 0, 0, cv2.BORDER_CONSTANT, value=(38, 42, 23)
        )
        cv2.putText(
            image,
            status,
            (22, image.shape[0] - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (232, 242, 249),
            1,
            cv2.LINE_AA,
        )
        if not cv2.imwrite(str(self.dest / f"{self.count:04}.jpg"), image):
            raise OSError("Could not write cleanup frame")
        with self.index.open("a", newline="") as f:
            w = csv.writer(f)
            if self.count == 0:
                w.writerow(("frame", "step", "time_s", "view"))
            w.writerow((self.count, step, step / self.hz, self.env.view))
        self.count += 1
