"""Shared pieces of the motion track: frames, the cuts, the base pose's geometry (the front still,
frame 33, lifted onto the shell) and the head pose's projection.

Pose: the cat's points P (units, x right, y up, z to the viewer) land in a frame at
c + k * (Q_x, -Q_y), Q = R P, R = Ry(yaw) Rx(pitch) Rz(roll) (three.js Euler order 'YXZ').
Positive yaw turns the nose to the viewer's right, positive pitch tips it down, positive roll
turns the head anticlockwise as the viewer sees it. k is frame px per unit, c the frame px of the
origin (mid-head)."""
import cv2
import numpy as np

from common import FRAMES, WORK, load_json, ref

MOTION = WORK / "motion"
N = 665  # frames in the video (the sing track has 666: the last is repeated)
# first frame of each shot (1-based), by frame differences and by eye (motion_track.py prints them)
CUTS = [1, 13, 41, 51, 104, 156, 209, 363, 412, 490, 586]
BASE = 33
REF_SCALE = 0.5  # frame px per front-reference px at the base pose


def gray(i):
    return cv2.imread(str(FRAMES / f"f{i:04d}.png"), cv2.IMREAD_GRAYSCALE)


def colour(i):
    return cv2.imread(str(FRAMES / f"f{i:04d}.png"))


def shot_of(i):
    return int(np.searchsorted(CUTS, i, side="right")) - 1


def rot(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def project(P, pose):
    """pose = (yaw, pitch, roll, k, cx, cy) -> frame px (n, 2) and the rotated points"""
    yaw, pitch, roll, k, cx, cy = pose
    Q = P @ rot(yaw, pitch, roll).T
    return np.column_stack([cx + k * Q[:, 0], cy - k * Q[:, 1]]), Q


def euler_of(R):
    """inverse of rot(): degrees (yaw, pitch, roll)"""
    pitch = np.degrees(np.arcsin(np.clip(-R[1, 2], -1, 1)))
    yaw = np.degrees(np.arctan2(R[0, 2], R[2, 2]))
    roll = np.degrees(np.arctan2(R[1, 0], R[1, 1]))
    return yaw, pitch, roll


class Base:
    """the front still in units: ref px <-> units, and the shell's front depth on the ref grid"""

    def __init__(self):
        from shell import Shell
        from export import surface_z

        self.sh = sh = Shell()
        self.surface_z = surface_z
        self.trace = load_json(WORK / "trace2d.json")
        self.ref = ref("front")
        cache = MOTION / "zmap.npy"
        if cache.exists():
            self.zmap = np.load(cache)
        else:
            ys, xs = np.mgrid[0:960:4, 0:960:4]
            z = np.full(xs.shape, np.nan)
            for a in range(xs.shape[0]):
                y = sh.uy(ys[a, 0])
                xl, xr = sh.extent(y)
                x = sh.ux(xs[a].astype(float))
                ok = (x > xl) & (x < xr)
                if ok.any():
                    z[a, ok] = sh.front_z(x[ok], y)
            MOTION.mkdir(parents=True, exist_ok=True)
            np.save(cache, z)
            self.zmap = z

    def lift(self, px):
        """ref px (n, 2) -> units (n, 3) on the shell's front"""
        px = np.asarray(px, float)
        x, y = self.sh.ux(px[:, 0]), self.sh.uy(px[:, 1])
        zi = cv2.remap(self.zmap.astype(np.float32), (px[:, 0:1] / 4).astype(np.float32), (px[:, 1:2] / 4).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
        return np.column_stack([x, y, zi])

    def base_pose(self):
        """the pose that puts the front still's points where they are in frame 33"""
        sh = self.sh
        k = sh.S * REF_SCALE
        return np.array([0.0, 0.0, 0.0, k, sh.mid * REF_SCALE, sh.cy * REF_SCALE])
