import cv2
import numpy as np


# ---------------------------------------------------------------------------------------------
# Batched edge-width measurement.
# FocusGate._fwhm_width_along_normal samples the gradient magnitude along each edge normal with one
# cv2.getRectSubPix call per sample (about 32,000 calls per face). The functions below take the same
# samples for all edge points at once. The arithmetic follows OpenCV's exactly, including its fused
# multiply-add, so for the same gradient image the widths are the same values in the same order.
# That arithmetic was matched against one OpenCV build and CPU. _batch_sampling_matches_opencv()
# checks it on the running machine; if it does not match, the original per-point loop is used.
# ---------------------------------------------------------------------------------------------
def _fma32(p, q, c):
    """float32 fused multiply-add: round(p*q + c) with a single rounding, like the CPU instruction."""
    x = p.astype(np.float64) * q.astype(np.float64)          # exact: two 24-bit mantissas fit in 53 bits
    cd = c.astype(np.float64)
    s = x + cd
    r = s.astype(np.float32)
    # The float64 sum may itself have been rounded. That only matters if it landed exactly halfway
    # between two float32 values; resolve those (extremely rare) cases with the exact rounding error.
    bb = s - x
    err = (x - (s - bb)) + (cd - bb)                          # TwoSum: s + err == x + c exactly
    if np.any(err != 0):
        rd = r.astype(np.float64)
        diff = s - rd
        cand = (err != 0) & (diff != 0) & np.isfinite(rd)
        if np.any(cand):
            toward = np.where(diff > 0, np.float32(np.inf), np.float32(-np.inf)).astype(np.float32)
            other = np.nextafter(r, toward)
            tie = cand & (np.abs(diff) == np.abs(other.astype(np.float64) - rd) * 0.5)
            flip = tie & (np.sign(err) == np.sign(diff))
            if np.any(flip):
                r = np.where(flip, other, r)
    return r


def _cv_floor(v32):
    """
    The integer pixel index OpenCV's getRectSubPix derives from a float32 coordinate. It matches
    floor() except for the single float32 just below a power of two (e.g. 127.99999237), where
    OpenCV lands on the next integer and uses a tiny negative weight. Reproduced here so the
    samples stay identical.
    """
    return np.floor(v32 + np.float32(1.0)).astype(np.int64) - 1


def _subpix_interior(mag, xx32, yy32):
    """cv2.getRectSubPix(mag, (1, 1), (x, y)) for interior points, bit for bit (FMA-contracted)."""
    ix = _cv_floor(xx32); iy = _cv_floor(yy32)
    a = (xx32 - ix.astype(np.float32)).astype(np.float32)
    b = (yy32 - iy.astype(np.float32)).astype(np.float32)
    one = np.float32(1.0)
    a11 = (one - a) * (one - b); a12 = a * (one - b); a21 = (one - a) * b; a22 = a * b
    s00 = mag[iy, ix]; s01 = mag[iy, ix + 1]; s10 = mag[iy + 1, ix]; s11 = mag[iy + 1, ix + 1]
    return _fma32(s11, a22, _fma32(s10, a21, _fma32(s01, a12, s00 * a11)))


_batch_ok = None


def _batch_sampling_matches_opencv():
    """True if _subpix_interior reproduces cv2.getRectSubPix exactly on this machine (checked once)."""
    global _batch_ok
    if _batch_ok is None:
        try:
            rng = np.random.default_rng(0)
            mag = rng.uniform(0, 300, (224, 224)).astype(np.float32)
            xx = rng.uniform(0, 222.9, 4000).astype(np.float32)
            yy = rng.uniform(0, 222.9, 4000).astype(np.float32)
            # Include the coordinates just below powers of two, where OpenCV rounds unusually.
            edge = np.array([np.nextafter(np.float32(2 ** k), np.float32(0)) for k in range(0, 8)], dtype=np.float32)
            xx[:8] = edge; yy[8:16] = edge
            ref = np.array([cv2.getRectSubPix(mag, (1, 1), (float(a), float(b)))[0, 0] for a, b in zip(xx, yy)], dtype=np.float32)
            _batch_ok = bool(np.array_equal(_subpix_interior(mag, xx, yy), ref))
        except Exception:
            _batch_ok = False
    return _batch_ok


def _edge_widths_batch(mag, gx, gy, ys, xs, max_r=8, bilinear=None):
    """Same result as calling FocusGate._fwhm_width_along_normal for each (y, x) in order."""
    if bilinear is None:
        bilinear = _subpix_interior
    H, W = mag.shape
    n = len(ys)
    ys = np.asarray(ys, dtype=np.int64); xs = np.asarray(xs, dtype=np.int64)
    gxx = gx[ys, xs].astype(np.float64); gyy = gy[ys, xs].astype(np.float64)
    sq = gxx * gxx + gyy * gyy
    # Python's float ** 0.5 (C pow), exactly as the original; numpy would use sqrt here.
    norm = np.array([v ** 0.5 for v in sq.tolist()], dtype=np.float64) if n else np.zeros(0)
    peak = mag[ys, xs].astype(np.float64)
    ok = (norm >= 1e-6) & (peak > 0)
    safe_norm = np.where(ok, norm, 1.0)
    nx = gxx / safe_norm; ny = gyy / safe_norm
    half = 0.5 * peak
    yf = ys.astype(np.float64); xf = xs.astype(np.float64)

    sides = []
    for sign in (-1.0, 1.0):
        V = np.zeros((max_r, n), dtype=np.float64)
        for t in range(1, max_r + 1):
            tt = float(sign * t)
            yy = yf + ny * tt; xx = xf + nx * tt
            inside = ok & ~((yy < 0) | (yy >= H - 1) | (xx < 0) | (xx >= W - 1))
            xx32 = xx.astype(np.float32); yy32 = yy.astype(np.float32)
            # After rounding to float32 a point can land on the last row/column, where OpenCV
            # takes its border path: hand those few to OpenCV itself.
            interior = inside & (_cv_floor(xx32) < W - 1) & (_cv_floor(yy32) < H - 1) & (xx32 >= 0) & (yy32 >= 0)
            idx = np.nonzero(interior)[0]
            if idx.size:
                V[t - 1, idx] = bilinear(mag, xx32[idx], yy32[idx]).astype(np.float64)
            for i in np.nonzero(inside & ~interior)[0]:
                V[t - 1, i] = float(cv2.getRectSubPix(mag, (1, 1), (float(xx[i]), float(yy[i])))[0, 0])
        prev_v = np.vstack([peak[None, :], V[:-1]])
        cond = (V <= half[None, :]) & (prev_v > half[None, :])
        has = cond.any(axis=0)
        k = cond.argmax(axis=0)                       # first crossing, 0-based (t = k + 1)
        cols = np.arange(n)
        v = V[k, cols]; pv = prev_v[k, cols]
        tt = sign * (k + 1).astype(np.float64)
        prev_t = np.where(k == 0, 0.0, sign * k.astype(np.float64))
        denom = pv - v
        small = np.abs(denom) < 1e-6
        frac = (pv - half) / np.where(small, 1.0, denom)
        cross = np.where(small, np.abs(tt), np.abs(prev_t + frac * (tt - prev_t)))
        sides.append((has, cross))

    (hl, cl), (hr, cr) = sides
    good = ok & hl & hr
    return (cl + cr)[good].tolist()



class FocusGate:
    def __init__(self, crop_size=224, pad=0.2, t_focus=0.55, t_blur=0.45, t_speaker=0.2, minimum_size=120):
        self.crop_size = crop_size
        self.pad = pad
        self.t_speaker = t_speaker
        self.t_focus = t_focus
        self.t_blur = t_blur
        self.minimum = minimum_size

    @staticmethod
    def _pad_bbox(x1, y1, x2, y2, w, h, pad):
        bw, bh = (x2 - x1), (y2 - y1)
        px, py = int(bw * pad), int(bh * pad)
        return (
            max(0, x1 - px),
            max(0, y1 - py),
            min(w, x2 + px),
            min(h, y2 + py),
        )

    @staticmethod
    def _kps_to_crop_and_scale(kps5, x1, y1, crop_w, crop_h, out_size):
        """
        kps5: (5,2) in full-image coords
        returns kps in out_size coords (e.g. 224x224)
        """
        kps = np.asarray(kps5, dtype=np.float32).reshape(5, 2).copy()
        kps[:, 0] -= float(x1)
        kps[:, 1] -= float(y1)

        sx = out_size / float(max(1, crop_w))
        sy = out_size / float(max(1, crop_h))
        kps[:, 0] *= sx
        kps[:, 1] *= sy
        return kps

    @staticmethod
    def _face_oval_mask(size, kps224):
        """
        Build a rotated ellipse mask covering the face area.
        kps224: (5,2) in 224x224 space (or crop_size space)
        """
        H = W = size
        kps = np.asarray(kps224, np.float32).reshape(5, 2)
        le, re, nose, lm, rm = kps

        eyes_c = (le + re) * 0.5
        mouth_c = (lm + rm) * 0.5
        center = 0.6 * eyes_c + 0.4 * mouth_c

        eye_dist = float(np.linalg.norm(re - le))
        em_dist = float(np.linalg.norm(mouth_c - eyes_c))

        r = max(eye_dist, em_dist)
        ax = int(max(12, 1.35 * r))
        ay = int(max(12, 1.75 * r))

        ax = int(ax * 0.80)
        ay = int(ay * 0.80)

        angle = float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))

        mask = np.zeros((H, W), np.uint8)
        cv2.ellipse(
            mask,
            (int(center[0]), int(center[1])),
            (ax, ay),
            angle, 0, 360,
            255, -1
        )
        return mask

    @staticmethod
    def _fwhm_width_along_normal(mag, gx, gy, y, x, max_r=12):
        gxx = float(gx[y, x])
        gyy = float(gy[y, x])
        norm = (gxx * gxx + gyy * gyy) ** 0.5
        if norm < 1e-6:
            return None

        nx = gxx / norm
        ny = gyy / norm

        peak = float(mag[y, x])
        if peak <= 0:
            return None

        half = 0.5 * peak
        H, W = mag.shape

        def sample(t):
            yy = y + ny * t
            xx = x + nx * t
            if yy < 0 or yy >= H - 1 or xx < 0 or xx >= W - 1:
                return 0.0
            return float(cv2.getRectSubPix(mag, (1, 1), (xx, yy))[0, 0])

        def find_crossing(sign):
            prev_t = 0.0
            prev_v = peak
            for t in range(1, max_r + 1):
                tt = float(sign * t)
                v = sample(tt)
                if v <= half and prev_v > half:
                    denom = (prev_v - v)
                    if abs(denom) < 1e-6:
                        return abs(tt)
                    frac = (prev_v - half) / denom
                    t_cross = abs(prev_t + frac * (tt - prev_t))
                    return float(t_cross)
                prev_t, prev_v = tt, v
            return None

        left = find_crossing(-1)
        right = find_crossing(+1)
        if left is None or right is None:
            return None

        return float(left + right)
    
    def _shrink_until_safe(self, mask, kernel, min_area_frac=0.18, max_iters=6):
        H, W = mask.shape
        min_area = min_area_frac * (H * W)

        def touches(m):
            return (
                m[0, :].any() or m[-1, :].any() or
                m[:, 0].any() or m[:, -1].any()
            )

        it = 0
        while touches(mask) and it < max_iters:
            mask2 = cv2.erode(mask, kernel, iterations=1)
            if cv2.countNonZero(mask2) < min_area:
                break
            mask = mask2
            it += 1

        reliable = (not touches(mask)) and (cv2.countNonZero(mask) >= min_area)
        return mask, reliable

    def _edge_widths(self, gray, mask=None):
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)

        if mask is not None:
            mag = mag.copy()
            mag[mask == 0] = 0.0

        nonzero = mag[mag > 0]
        if nonzero.size < 200:
            return None

        thresh = np.percentile(nonzero, 88)
        ys, xs = np.where(mag >= thresh)
        if ys.size == 0:
            return None

        step = max(1, int(ys.size / 2000))
        if _batch_sampling_matches_opencv():
            # Same widths as calling _fwhm_width_along_normal on each point in turn.
            widths = _edge_widths_batch(mag, gx, gy, ys[::step], xs[::step], max_r=8)
        else:
            widths = []
            for y, x in zip(ys[::step], xs[::step]):
                w = self._fwhm_width_along_normal(mag, gx, gy, int(y), int(x), max_r=8)
                if w is not None:
                    widths.append(w)

        return widths if widths else None

    def _cpbd_like_score(self, gray, mask=None):
        """
        Returns ~0..1 (higher = sharper)
        Uses distribution of edge widths. Wide edges => blur.
        """
        if gray.dtype != np.uint8:
            gray = gray.astype(np.uint8)

        widths = self._edge_widths(gray, mask=mask)
        if widths is None:
            return 0.0

        widths = np.asarray(widths, np.float32)

        widths = np.sort(widths)
        n = widths.size
        lo = int(0.10 * n)
        hi = int(0.90 * n)
        core = widths[lo:hi] if hi > lo else widths

        w = float(core.mean())

        m0 = 4.5
        s = 1.6
        score = 1.0 / (1.0 + np.exp((w - m0) / s))
        return float(score)

    def score(self, bgr, bbox, kps=None, return_debug=False):
        H, W = bgr.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        bw = x2 - x1
        bh = y2 - y1
        if min(bw, bh) < self.minimum:
            return 1.0 if not return_debug else (1.0, None, None)


        x1, y1, x2, y2 = self._pad_bbox(x1, y1, x2, y2, W, H, self.pad)

        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return (None, None, None) if return_debug else None

        ch, cw = crop.shape[:2]
        crop224 = cv2.resize(crop, (self.crop_size, self.crop_size), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(crop224, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        mask = None
        if kps is not None:
            kps_rs = self._kps_to_crop_and_scale(kps, x1, y1, cw, ch, self.crop_size)
            mask = self._face_oval_mask(self.crop_size, kps_rs)
        if mask is not None:
            k = max(3, int(self.crop_size * 0.035) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

            mask, reliable = self._shrink_until_safe(mask, kernel=kernel, min_area_frac=0.18, max_iters=6)
            if not reliable:
                return None if not return_debug else (None, crop224, mask)

        score = self._cpbd_like_score(gray, mask=mask)

        if return_debug:
            return score, crop224, mask
        return score
    
    @staticmethod
    def overlay_mask(crop224, mask, alpha=0.35):
        """
        Returns BGR image with green mask overlay + contour.
        """
        if mask is None:
            return crop224

        out = crop224.copy()

        overlay = out.copy()
        overlay[mask > 0] = (0, 255, 0)

        out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)

        return out

    def is_focused(self, score, prev=None, speaker=False):
        t_blur = self.t_speaker if speaker else self.t_blur
        t_focus = self.t_speaker if speaker else self.t_focus
        if score is None:
            return prev
        if prev is None:
            return score >= t_focus
        if prev:
            return False if score <= t_blur else True
        else:
            return True if score >= t_focus else False
