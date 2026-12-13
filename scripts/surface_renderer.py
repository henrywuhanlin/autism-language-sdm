"""Cortical-surface rendering for the surface panels (ms_surfaces.py).

Display mesh: the HCP S1200 group-average inflated surface, 32k fs_LR (MSMAll), read from external/S1200_32k_fs_LR.
The volumes are sampled between the S1200 white and pial surfaces, which are in MNI152 space: for every vertex, ten
points on the line from its white-surface position to its pial position (the cortical ribbon).

Provided here: the mesh with its vertex normals and curvature (the group sulcal depth, oriented positive in sulci), the
camera of each view, the tile windows and a triangle collection drawn with Gouraud shading, so that lighting computed
per vertex (ms_surfaces.py: one soft light from the viewer's upper left plus a small Blinn-Phong highlight) is
interpolated across each triangle and the surface reads as smooth at any mesh resolution. Rendering is orthographic.
Every tile uses a window of the same size in mm (the largest silhouette of the four views plus WIN_PAD mm a side), so
all brains are on a common scale, and each window is centred on its own view's silhouette, so that the medial brain
sits directly beneath its lateral brain.
"""
import os

import nibabel as nb
import numpy as np
from matplotlib.collections import Collection
from scipy.ndimage import map_coordinates

from config import EXTERNAL

FSLR_DIR = EXTERNAL / "S1200_32k_fs_LR"
OVERLAY_SHADE = 0.30                  # how much of the lighting the overlay colours keep
SPECULAR = 0.12                       # strength of the Blinn-Phong highlight
WIN_PAD = 6.0                         # mm of clear space round the brain in each tile
N_DEPTH = 10                          # ribbon samples per vertex

# Camera per (hemisphere, view): forward and up in world mm; screen-right is forward x up, which puts the frontal pole
# on the left in a left-lateral view.
_X, _Z = np.array([1., 0, 0]), np.array([0, 0, 1.])
CAM = {("left", "lateral"): (_X, _Z), ("left", "medial"): (-_X, _Z),
       ("right", "lateral"): (-_X, _Z), ("right", "medial"): (_X, _Z)}


class GouraudMesh(Collection):
    """Depth-sorted triangles with a colour at every corner, drawn with Agg's Gouraud interpolation, so lighting varies
    smoothly across each face instead of stepping from face to face. `tris` is (n, 3, 2) in data units, `colors`
    (n, 3, 4) RGBA, both already in far-to-near order."""

    def __init__(self, tris, colors, **kw):
        super().__init__(**kw)
        self._tris = np.asarray(tris, float)
        self._cols = np.asarray(colors, float)

    def get_datalim(self, transData):
        from matplotlib.transforms import Bbox
        return Bbox.from_extents(*self._tris.reshape(-1, 2).min(0), *self._tris.reshape(-1, 2).max(0))

    def draw(self, renderer):
        from matplotlib.transforms import IdentityTransform
        gc = renderer.new_gc()
        gc.set_antialiased(False)
        gc.set_linewidth(0)
        pts = self.axes.transData.transform(self._tris.reshape(-1, 2)).reshape(-1, 3, 2)
        renderer.draw_gouraud_triangles(gc, pts, self._cols, IdentityTransform())
        gc.restore()


def _vertex_normals(c, f):
    fn = np.cross(c[f[:, 1]] - c[f[:, 0]], c[f[:, 2]] - c[f[:, 0]])
    vn = np.zeros_like(c)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9)


def _sulcal_sign(c, f, iters=3):
    """A curvature proxy from geometry alone: how far each vertex sits below the mean of its neighbours along its
    normal (positive in sulci), lightly smoothed over the mesh. Used to orient the sulcal depth map."""
    n = len(c)
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    deg = np.bincount(i, minlength=n).astype(float)

    def smooth(x):
        acc = np.zeros_like(x)
        np.add.at(acc, i, x[j])
        return acc / np.maximum(deg, 1)[:, None] if x.ndim == 2 else acc / np.maximum(deg, 1)

    lap = smooth(c) - c
    val = (lap * _vertex_normals(c, f)).sum(1)
    for _ in range(iters):
        val = smooth(val)
    return val / (np.std(val) + 1e-9) * 0.1        # scaled to the range of FreeSurfer curv


class Surf:
    """The S1200 inflated display mesh, its vertex normals and curvature, plus the white/pial pair used to sample the
    volumes."""

    def __init__(self, fslr_dir=FSLR_DIR):
        self.pial, self.white, self.faces, self.curv, self.disp, self.vnorm = {}, {}, {}, {}, {}, {}
        d = str(fslr_dir)
        sulc = nb.load(os.path.join(d, "S1200.sulc_MSMAll.32k_fs_LR.dscalar.nii"))
        sdat = np.asarray(sulc.dataobj)[0]
        bm = sulc.header.get_axis(1)
        for h, H in (("left", "L"), ("right", "R")):
            def g(k):
                return nb.load(os.path.join(d, f"S1200.{H}.{k}_MSMAll.32k_fs_LR.surf.gii")).darrays
            pi, wh, mi, inf = g("pial"), g("white"), g("midthickness"), g("inflated")
            self.pial[h], self.white[h], self.faces[h] = pi[0].data.astype(float), wh[0].data.astype(float), pi[1].data
            mid, c = mi[0].data.astype(float), inf[0].data.astype(float)
            self.disp[h] = c
            cv = np.zeros(len(c))
            want = "CIFTI_STRUCTURE_CORTEX_LEFT" if H == "L" else "CIFTI_STRUCTURE_CORTEX_RIGHT"
            for name, sl, m in bm.iter_structures():
                if name == want:
                    cv[m.vertex] = sdat[sl]
            # Orient sulc like FreeSurfer curv (positive in sulci): compare it with a geometric sulcal-depth proxy
            # from the midthickness mesh.
            proxy = _sulcal_sign(mid, self.faces[h])
            if np.corrcoef(proxy[cv != 0], cv[cv != 0])[0, 1] < 0:
                cv = -cv
            self.curv[h] = cv / (np.std(cv[cv != 0]) + 1e-9) * 0.1
        for h in ("left", "right"):
            self.vnorm[h] = _vertex_normals(self.disp[h], self.faces[h])
        # One window size for every tile, each window centred on its own view's silhouette: a hemisphere is longer
        # behind its centre than in front, so a lateral view and its medial view are mirror images with different
        # centres, and with one shared window the two rows would not line up.
        self.centre, w, hgt = {}, 0.0, 0.0
        for (h, v), (fwd, up) in CAM.items():
            r = np.cross(fwd, up)
            sx, sy = self.disp[h] @ r, self.disp[h] @ up
            self.centre[(h, v)] = ((sx.min() + sx.max()) / 2, (sy.min() + sy.max()) / 2)
            w = max(w, sx.max() - sx.min())
            hgt = max(hgt, sy.max() - sy.min())
        self.win_size = (w + 2 * WIN_PAD, hgt + 2 * WIN_PAD)
        self.aspect = self.win_size[1] / self.win_size[0]
        self._ribbon = {}

    def window(self, hemi, view):
        """(x0, x1, y0, y1) in mm for one tile: common size, centred on the brain."""
        cx, cy = self.centre[(hemi, view)]
        w, hgt = self.win_size
        return (cx - w / 2, cx + w / 2, cy - hgt / 2, cy + hgt / 2)

    def ribbon(self, h):
        """(vertices, N_DEPTH, 3): points from the white to the pial surface, in MNI mm."""
        if h not in self._ribbon:
            t = np.linspace(0, 1, N_DEPTH)[None, :, None]
            self._ribbon[h] = self.white[h][:, None, :] + t * (self.pial[h] - self.white[h])[:, None, :]
        return self._ribbon[h]


def sample(img, pts, order):
    """Volume values at world-mm points: order 0 = nearest voxel, 1 = trilinear."""
    ijk = nb.affines.apply_affine(np.linalg.inv(img.affine), pts.reshape(-1, 3)).T
    v = map_coordinates(np.asarray(img.dataobj, dtype=float), ijk, order=order, mode="constant", cval=0.0)
    return v.reshape(pts.shape[:2])
