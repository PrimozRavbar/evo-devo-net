"""Phase 3 world: several moving odor patches whose worth (food or poison) is a nonlinear function of their
odor and a context cue.

* Patches: n_patches narrow Gaussians (patch_sigma) that drift at patch_speed and bounce off the walls.
* Odors: each patch carries a feature vector f in [0, 1]^F; at a point the reading of odor channel c is the
  mixture sum_j f_jc * conc_j. Overlapping patches blend.
* Worth: v_j = tanh(gain * teacher(f_j, cue)), a fixed random MLP (teacher_hidden units) calibrated so
  about half the patches are food (v > 0) and half poison. The cue (cue_dims bits, one draw per trial)
  changes which odors are good, so the same smell can be food in one trial and poison in the next. With
  worth_odd the teacher is made odd in the cue (flipping the cue flips every worth), so no readout that
  ignores the cue, linear or not, predicts worth: steering needs odor x cue products.
* Value of a point: sum_j v_j conc_j. The score of a trial is the mean, over its steps, of the value at the
  animal minus the value it would have had standing still at its start point (so drifting patches add no
  free score or penalty).
* Sensors (fixed directions, the body does not turn): for each of R ring positions and each odor channel,
  the divisively normalized contrast (x - ring mean) / (ring mean + eps), squashed by tanh; then for each
  channel the log level of the ring mean (scaled); then the cue bits. n_sensors = R * F + F + cue_dims.

All trial state is packed in one tensor (..., D) so the network code can treat it as opaque.
"""
from __future__ import annotations

import math

import torch


class MultiPatchWorld:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        self.Pn, self.F, self.C, self.R = cfg.n_patches, cfg.n_odors, cfg.cue_dims, cfg.odor_ring
        self.n_sensors = self.R * self.F + self.F + self.C
        Pn, F, C = self.Pn, self.F, self.C
        self.o_c, self.o_v, self.o_f = 0, 2 * Pn, 4 * Pn                       # centers, velocities, features
        self.o_w, self.o_cue = self.o_f + Pn * F, self.o_f + Pn * F + Pn      # worths, cue
        self.D = self.o_cue + C
        self.ring_ang = 2 * math.pi * torch.arange(self.R, device=device) / self.R
        # the teacher: fixed by teacher_seed, the same in every env and run
        g = torch.Generator().manual_seed(cfg.teacher_seed)
        H = cfg.teacher_hidden
        self.t_W1 = (torch.randn(F + C, H, generator=g) * 2.0 / math.sqrt(F + C)).to(device)
        self.t_b1 = (torch.randn(H, generator=g) * 0.5).to(device)
        self.t_W2 = (torch.randn(H, generator=g) / math.sqrt(H)).to(device)
        f = torch.rand(20000, F, generator=g).to(device)
        cue = torch.where(torch.rand(20000, C, generator=g) < 0.5, -1.0, 1.0).to(device)
        u = self._teacher(f, cue)
        # centre within each cue state: under every cue about half the patches are food, so the cue alone
        # never says "approach" or "stay" (a shortcut a linear policy would take)
        idx = self._cue_index(cue)
        self.t_mid = torch.stack([u[idx == k].median() for k in range(2 ** C)])
        self.t_scale = (u - self.t_mid[idx]).std().clamp(min=1e-6)

    def _cue_index(self, cue):
        bits = (cue > 0).long()
        return (bits * (2 ** torch.arange(self.C, device=cue.device))).sum(-1)

    # ---------------------------------------------------------------- teacher
    def _teacher_raw(self, f, cue):
        x = torch.cat([2 * f - 1, cue], -1)
        return torch.tanh(x @ self.t_W1 + self.t_b1) @ self.t_W2

    def _teacher(self, f, cue):
        u = self._teacher_raw(f, cue)
        if self.cfg.worth_odd:                                              # flipping the cue flips the worth:
            u = 0.5 * (u - self._teacher_raw(f, -cue))                      # no cue-blind (e.g. linear) odor
        return u                                                            # readout predicts it

    def worth(self, f, cue):
        """f (..., F), cue (..., C) -> (...,) in (-1, 1): > 0 food, < 0 poison."""
        mid = self.t_mid[self._cue_index(cue)]
        return torch.tanh(self.cfg.worth_gain * (self._teacher(f, cue) - mid) / self.t_scale)

    # ---------------------------------------------------------------- packing
    def centers(self, s):
        return s[..., self.o_c:self.o_v].unflatten(-1, (self.Pn, 2))

    def features(self, s):
        return s[..., self.o_f:self.o_w].unflatten(-1, (self.Pn, self.F))

    def worths(self, s):
        return s[..., self.o_w:self.o_cue]

    def cue(self, s):
        return s[..., self.o_cue:]

    def draw(self, P, nb, g):
        """(P, nb, D) fresh trial states."""
        dev, Pn, F, C = self.device, self.Pn, self.F, self.C
        c = torch.rand(P, nb, Pn, 2, generator=g, device=dev)
        ang = 2 * math.pi * torch.rand(P, nb, Pn, generator=g, device=dev)
        v = self.cfg.patch_speed * torch.stack([ang.cos(), ang.sin()], -1)
        f = torch.rand(P, nb, Pn, F, generator=g, device=dev)
        cue = torch.where(torch.rand(P, nb, C, generator=g, device=dev) < 0.5, -1.0, 1.0)
        w = self.worth(f, cue[..., None, :].expand(P, nb, Pn, C))
        return torch.cat([c.flatten(-2), v.flatten(-2), f.flatten(-2), w, cue], -1)

    def move(self, s):
        """One step of patch drift; patches bounce off the walls."""
        c = self.centers(s) + s[..., self.o_v:self.o_f].unflatten(-1, (self.Pn, 2))
        v = s[..., self.o_v:self.o_f].unflatten(-1, (self.Pn, 2))
        out = (c < 0) | (c > 1)
        v = torch.where(out, -v, v)
        c = torch.where(c < 0, -c, torch.where(c > 1, 2 - c, c))
        return torch.cat([c.flatten(-2), v.flatten(-2), s[..., self.o_f:]], -1)

    # ---------------------------------------------------------------- the animal's view
    def conc(self, p, s):
        """p (..., 2) -> (..., Pn) concentration of each patch."""
        d2 = (p[..., None, :] - self.centers(s)).pow(2).sum(-1)
        return torch.exp(-d2 / (2 * self.cfg.patch_sigma ** 2))

    def value(self, a, s):
        return (self.conc(a, s) * self.worths(s)).sum(-1)

    def value_grad(self, a, s):
        k = self.conc(a, s) * self.worths(s)                                 # (..., Pn)
        return (k[..., None] * (self.centers(s) - a[..., None, :])).sum(-2) / self.cfg.patch_sigma ** 2

    def sense(self, a, s):
        """a (..., 2) -> (..., n_sensors)."""
        cfg = self.cfg
        p = a[..., None, :] + cfg.sensor_radius * torch.stack([self.ring_ang.cos(), self.ring_ang.sin()], -1)
        s_r = s[..., None, :]                                                # broadcast over the ring
        x = (self.conc(p, s_r)[..., None] * self.features(s_r)).sum(-2)      # (..., R, F) mixed odors
        m = x.mean(-2, keepdim=True)
        contrast = torch.tanh(cfg.contrast_gain * (x - m) / (m + cfg.odor_eps))
        level = torch.tanh((torch.log(m.squeeze(-2) + 1e-4) + 4) / 4)       # about -1 (nothing) .. +1 (on a patch)
        return torch.cat([contrast.flatten(-2), level, self.cue(s)], -1)

    def found(self, a, s):
        """1 where the animal ends within found_radius of a food patch."""
        d = (a[..., None, :] - self.centers(s)).norm(dim=-1)
        return ((d < self.cfg.found_radius) & (self.worths(s) > 0)).any(-1).float()
