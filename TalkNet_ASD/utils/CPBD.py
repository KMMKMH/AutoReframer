import cv2
import numpy as np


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

        widths = []
        step = max(1, int(ys.size / 2000))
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
