"""Model variant patches for the Stage-5..7 audit & method probes (shared by
training harness and CPU evaluation). Upstream sources are never modified.

apply_variant(name) monkeypatches model.MGSTNET classes. Must be called BEFORE
building a model and BEFORE unpickling a variant checkpoint (forward semantics
come from the class at load time).

Variants:
  none                     upstream behavior (adaptive nodevecs frozen at init,
                           audit R12) — reproduces the paper
  nodevec-register         wrap nodevec{1,2}_list in nn.ParameterList so Adam
                           trains the adaptive graph (F1-B)
  nodevec-register-topkK   trained adaptive graph whose adjacency is sparsified
                           per row to the top-K entries (renormalized) —
                           "learnable sparse adaptive graph" (Stage-7 probe)
  no-adaptive              drop the adaptive support entirely (F1-C); branches
                           without a fixed graph (Chicago poi) are skipped.
                           Upstream's --addaptadj CLI flag cannot express this
                           (stock forward would crash, audit R3).
  ccf                      context-conditioned fusion: gatedFusion gains a
                           sample-level context bias FC_c(globalpool(HT)) so the
                           gate z depends on the input sample (F2 fix probe)
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_variant(name: str):
    import model.MGSTNET as M

    if name in ("none", None, ""):
        return

    if name == "nodevec-register" or name.startswith("nodevec-register-topk"):
        topk = None
        if name.startswith("nodevec-register-topk"):
            topk = int(name.rsplit("topk", 1)[1])
        _orig_init = M.STSemModule.__init__

        def _init(self, *a, **kw):
            _orig_init(self, *a, **kw)
            if isinstance(self.nodevec1_list, list):
                self.nodevec1_list = nn.ParameterList(
                    [p if isinstance(p, nn.Parameter) else nn.Parameter(p)
                     for p in self.nodevec1_list])
                self.nodevec2_list = nn.ParameterList(
                    [p if isinstance(p, nn.Parameter) else nn.Parameter(p)
                     for p in self.nodevec2_list])

        M.STSemModule.__init__ = _init

        if topk is not None:
            def _forward_topk(self, graph_feature, grid_node_map):
                batch_size, T, D, N = graph_feature.shape
                new_supports = [None, None, None]
                if self.gcn_bool:
                    for i in range(len(self.support_lists)):
                        adp = F.softmax(
                            F.relu(torch.mm(self.nodevec1_list[i], self.nodevec2_list[i])),
                            dim=1)
                        k = min(topk, adp.shape[1])
                        topv, topi = adp.topk(k, dim=1)
                        mask = torch.zeros_like(adp).scatter(1, topi, 1.0)
                        adp = adp * mask
                        adp = adp / adp.sum(dim=1, keepdim=True).clamp_min(1e-9)
                        new_supports[i] = (self.support_lists[i] + [adp]) if self.support_lists[i] else [adp]
                graph_output = graph_feature.permute(0, 2, 3, 1).contiguous()
                for layer in range(self.layers):
                    road_graph_output = self.road_gcn[layer](graph_output, new_supports[0])
                    risk_graph_output = self.risk_gcn[layer](graph_output, new_supports[1])
                    poi_graph_output = self.poi_gcn[layer](graph_output, new_supports[2])
                    graph_output = road_graph_output + risk_graph_output + poi_graph_output
                graph_output = torch.unsqueeze(graph_output, dim=4).permute(0, 3, 1, 2, 4)
                graph_output = self.tcn(graph_output).contiguous().view(batch_size * N, -1, 64)
                graph_output = graph_output[:, -1].view(batch_size, N, -1).contiguous()
                grid_node_map_tmp = torch.from_numpy(grid_node_map).to(graph_feature.device).repeat(batch_size, 1, 1)
                graph_output = torch.bmm(grid_node_map_tmp, graph_output).permute(0, 2, 1) \
                    .view(batch_size, -1, self.north_south_map, self.west_east_map)
                return graph_output

            M.STSemModule.forward = _forward_topk
        return

    if name == "no-adaptive":
        _orig_init = M.STSemModule.__init__

        def _init_no_adp(self, *a, **kw):
            kw["addaptadj"] = False  # consistent with the no-adaptive forward
            _orig_init(self, *a, **kw)

        M.STSemModule.__init__ = _init_no_adp

        def _forward_no_adaptive(self, graph_feature, grid_node_map):
            """Upstream STSemModule.forward minus the adaptive-graph support.

            Branches without a fixed graph (Chicago poi) are skipped: upstream's
            poi branch there is adaptive-only, so 'no-adaptive' removes it.
            """
            batch_size, T, D, N = graph_feature.shape
            graph_output = graph_feature.permute(0, 2, 3, 1).contiguous()
            for layer in range(self.layers):
                acc = 0
                for gcn, sup in ((self.road_gcn, self.support_lists[0]),
                                 (self.risk_gcn, self.support_lists[1]),
                                 (self.poi_gcn, self.support_lists[2])):
                    if sup:
                        acc = acc + gcn[layer](graph_output, sup)
                graph_output = acc
            graph_output = torch.unsqueeze(graph_output, dim=4).permute(0, 3, 1, 2, 4)
            graph_output = self.tcn(graph_output).contiguous().view(batch_size * N, -1, 64)
            graph_output = graph_output[:, -1].view(batch_size, N, -1).contiguous()
            grid_node_map_tmp = torch.from_numpy(grid_node_map).to(graph_feature.device).repeat(batch_size, 1, 1)
            graph_output = torch.bmm(grid_node_map_tmp, graph_output).permute(0, 2, 1) \
                .view(batch_size, -1, self.north_south_map, self.west_east_map)
            return graph_output

        M.STSemModule.forward = _forward_no_adaptive
        return

    if name in ("ccf", "ccf-frozen"):
        _orig_gate_init = M.gatedFusion.__init__

        def _gate_init(self, D, bn_decay=0.2):
            _orig_gate_init(self, D, bn_decay)
            self.FC_c = nn.Conv2d(D, D, kernel_size=1, bias=True)
            if name == "ccf-frozen":
                # param-matched control: context projection present but frozen
                for p in self.FC_c.parameters():
                    p.requires_grad_(False)

        M.gatedFusion.__init__ = _gate_init

        def _gate_forward(self, HS, HT):
            XS = self.FC_xs(HS)
            XT = self.FC_xt(HT)
            ctx = F.adaptive_avg_pool2d(HT, 1)  # (B, D, 1, 1): sample-level context
            c = self.FC_c(ctx)
            z = torch.sigmoid(torch.add(torch.add(XS, XT), c))
            H = torch.add(torch.mul(z, HS), torch.mul(1 - z, HT))
            H = self.FC_h(H)
            return H

        M.gatedFusion.forward = _gate_forward
        return

    if name.startswith("loss-p5-a") and "b" in name:
        # Followup S2 zero-weight diagnostic: w = 0.05*beta (zeros), 0.5+alpha*|z|
        # (positives). Name format: loss-p5-a<alpha>b<beta>, e.g. loss-p5-a1b2.
        import lib.utils as U

        body = name[len("loss-p5-a"):]
        a_str, b_str = body.split("b")
        alpha, beta = float(a_str), float(b_str)

        def _mask_loss_ab(predicts, labels, region_mask, data_type="nyc"):
            region_mask = torch.from_numpy(region_mask).to(predicts.device)
            region_mask = region_mask / region_mask.mean()
            loss = ((labels - predicts) * region_mask) ** 2
            ratio = torch.full_like(labels, 0.05 * beta)
            pos = labels > 0
            ratio[pos] = 0.5 + alpha * labels[pos].clamp(max=1.0)
            return torch.mean(loss * ratio)

        U.mask_loss = _mask_loss_ab
        return

    if name in ("loss-mag-v2", "loss-posconst-v2", "lossposconst2"):
        name = "loss-posconst-v2" if name == "lossposconst2" else name
        # 5.5 Phase 2 frozen definitions (P1-A/P1-C fixes):
        #   phi(y_raw) = clamp(log1p(y_raw)/log1p(ymax_train), max=1)
        #   loss-mag-v2      : w = {0: 0.05, y>0: 0.5 + 1.0*phi}
        #   loss-posconst-v2 : w = {0: 0.05, y>0: cbar},
        #       cbar = 0.5 + 1.0 * E[phi | ACTIVE targets]
        # active targets = train-period targets AFTER the 672-step weekly warmup,
        # intersected with the top-50 risk mask, restricted to y > 0 — exactly the
        # population the masked loss weighs. Train-only statistics.
        import lib.utils as U

        _stats2 = {}

        def _train_stats2():
            if "mu" in _stats2:
                return _stats2
            import pickle as pkl
            with open(os.environ["P5_ALL_DATA"], "rb") as f:
                data = pkl.load(f)
            y = np.asarray(data[:, 0], dtype=np.float64)
            n_train = int(y.shape[0] * 0.6)
            ytr = y[:n_train]
            mu, sd = ytr.mean(), ytr.std()
            ymax = ytr.max()
            warm = 4 * 7 * 24
            act = ytr[warm:]
            from lib.dataloader import get_mask as _gm
            m = _gm(os.path.join(
                os.path.dirname(os.environ["P5_ALL_DATA"]), "risk_mask.pkl"))
            active = act[(m >= 1)[None, :, :] & (act > 0)]
            phi_act = np.clip(np.log1p(active) / np.log1p(ymax), None, 1.0)
            _stats2.update(mu=float(mu), sd=float(sd), ymax=float(ymax),
                           ephi_active=float(phi_act.mean()))
            return _stats2

        def _phi_w(yraw_np, st):
            phi = np.log1p(np.clip(yraw_np, 0, None)) / np.log1p(st["ymax"])
            return np.clip(phi, None, 1.0)

        def _mask_loss_mag2(predicts, labels, region_mask, data_type="nyc"):
            region_mask = torch.from_numpy(region_mask).to(predicts.device)
            region_mask = region_mask / region_mask.mean()
            loss = ((labels - predicts) * region_mask) ** 2
            st = _train_stats2()
            yraw = np.clip(np.round(labels.detach().cpu().numpy() * st["sd"] + st["mu"]), 0, None)
            phi = _phi_w(yraw, st)
            w = np.where(labels.cpu().numpy() > 0, 0.5 + 1.0 * phi, 0.05)
            return torch.mean(loss * torch.from_numpy(w.astype(np.float32)).to(loss.device))

        def _mask_loss_posconst2(predicts, labels, region_mask, data_type="nyc"):
            region_mask = torch.from_numpy(region_mask).to(predicts.device)
            region_mask = region_mask / region_mask.mean()
            loss = ((labels - predicts) * region_mask) ** 2
            st = _train_stats2()
            cbar = 0.5 + 1.0 * st["ephi_active"]
            w = torch.where(labels > 0, torch.tensor(float(cbar)), torch.tensor(0.05))
            return torch.mean(loss * w.to(loss.device))

        U.mask_loss = _mask_loss_mag2 if name == "loss-mag-v2" else _mask_loss_posconst2
        return

    if name in ("loss-mag", "loss-posconst"):
        # Stage B: true magnitude-aware weight vs matched
        # constant control, both normalization-invariant.
        #   phi(y_raw) = log1p(y_raw) / log1p(max_train_count)   (train-only stats)
        #   loss-mag      : w_pos = 0.5 + alpha * phi(y_raw), alpha = 1
        #   loss-posconst : w_pos = cbar = 0.5 + alpha * E_train[phi | y>0]
        # Both read the training data path from env P5_ALL_DATA (set by run_variant).
        import lib.utils as U

        _stats = {}

        def _train_stats():
            if "mu" in _stats:
                return _stats
            import pickle as pkl
            with open(os.environ["P5_ALL_DATA"], "rb") as f:
                data = pkl.load(f)
            y = np.asarray(data[:, 0], dtype=np.float64)
            ytr = y[: int(y.shape[0] * 0.6)]
            mu, sd = ytr.mean(), ytr.std()
            ymax = ytr.max()
            pos = ytr[ytr > 0]
            phi = np.log1p(pos) / np.log1p(ymax)
            _stats.update(mu=mu, sd=sd, ymax=ymax, ephi=float(phi.mean()))
            return _stats

        def _to_raw(zlabel, st):
            yraw = zlabel * st["sd"] + st["mu"]
            return np.clip(np.round(yraw), 0, None)

        def _mask_loss_mag(predicts, labels, region_mask, data_type="nyc"):
            region_mask = torch.from_numpy(region_mask).to(predicts.device)
            region_mask = region_mask / region_mask.mean()
            loss = ((labels - predicts) * region_mask) ** 2
            st = _train_stats()
            yraw = _to_raw(labels.detach().cpu().numpy(), st)
            phi = np.log1p(yraw) / np.log1p(st["ymax"])
            w = np.where(labels.cpu().numpy() > 0, 0.5 + 1.0 * phi, 0.05)
            return torch.mean(loss * torch.from_numpy(w.astype(np.float32)).to(loss.device))

        def _mask_loss_posconst(predicts, labels, region_mask, data_type="nyc"):
            region_mask = torch.from_numpy(region_mask).to(predicts.device)
            region_mask = region_mask / region_mask.mean()
            loss = ((labels - predicts) * region_mask) ** 2
            st = _train_stats()
            cbar = 0.5 + 1.0 * st["ephi"]
            w = torch.where(labels > 0, torch.tensor(cbar), torch.tensor(0.05))
            return torch.mean(loss * w.to(loss.device))

        U.mask_loss = _mask_loss_mag if name == "loss-mag" else _mask_loss_posconst
        return

    if name.startswith("loss-p5-g"):
        # Gamma-family probe: w_pos = 0.5 + alpha*phi^gamma
        # with phi = clamp(|z-label|, 0, 1), alpha fixed at 1.
        # Name format: loss-p5-g<gamma>, e.g. loss-p5-g0.5 (gamma=1 == loss-p5-mild).
        import lib.utils as U

        gamma = float(name[len("loss-p5-g"):])

        def _mask_loss_g(predicts, labels, region_mask, data_type="nyc"):
            region_mask = torch.from_numpy(region_mask).to(predicts.device)
            region_mask = region_mask / region_mask.mean()
            loss = ((labels - predicts) * region_mask) ** 2
            ratio = torch.full_like(labels, 0.05)
            pos = labels > 0
            phi = labels[pos].abs().clamp(max=1.0)
            ratio[pos] = 0.5 + 1.0 * phi.pow(gamma)
            return torch.mean(loss * ratio)

        U.mask_loss = _mask_loss_g
        return

    if name.startswith("loss-p5-hz"):
        # Followup S3 selective hard-zero suppression:
        # L = L_P5(alpha=1) + lam * mean(relu(zpred - tau_q)^2) over zero cells,
        # where tau_q = per-batch (1-q) quantile of zero-cell predictions, i.e.
        # the top-q% highest zero-cell predictions are suppressed.
        # Name format: loss-p5-hz<q>l<lam>, e.g. loss-p5-hz10l0.3 (q in percent).
        import lib.utils as U

        body = name[len("loss-p5-hz"):]
        q_str, l_str = body.split("l")
        q_pct, lam = float(q_str), float(l_str)

        def _mask_loss_hz(predicts, labels, region_mask, data_type="nyc"):
            region_mask = torch.from_numpy(region_mask).to(predicts.device)
            region_mask = region_mask / region_mask.mean()
            loss = ((labels - predicts) * region_mask) ** 2
            ratio = torch.full_like(labels, 0.05)
            pos = labels > 0
            ratio[pos] = 0.5 + 1.0 * labels[pos].clamp(max=1.0)
            base = torch.mean(loss * ratio)
            zmask = labels <= 0
            zpreds = predicts[zmask]
            if zpreds.numel() > 100:
                tau = torch.quantile(zpreds.detach(), 1.0 - q_pct / 100.0)
                l_hz = torch.mean(torch.relu(zpreds - tau) ** 2)
                return base + lam * l_hz
            return base

        U.mask_loss = _mask_loss_hz
        return

    if name == "loss-gscale":
        # Global-scale control (ICAIIC 2027 review R1-W5): multiply BOTH levels of
        # the collapsed standard scheme by s = cbar/0.5, where cbar is exactly the
        # loss-posconst-v2 matched constant (same active-target expectation, so the
        # positive weight equals the matched arm's). The positive-to-zero ratio
        # stays at 10:1 as in base, so gscale-vs-base isolates a pure loss-scale
        # effect and gscale-vs-matched isolates the ratio at fixed positive scale.
        import lib.utils as U

        _gs = {}

        def _gs_stats():
            if "s" in _gs:
                return _gs
            import pickle as pkl
            with open(os.environ["P5_ALL_DATA"], "rb") as f:
                data = pkl.load(f)
            y = np.asarray(data[:, 0], dtype=np.float64)
            ytr = y[: int(y.shape[0] * 0.6)]
            ymax = ytr.max()
            warm = 4 * 7 * 24
            act = ytr[warm:]
            from lib.dataloader import get_mask as _gm
            m = _gm(os.path.join(
                os.path.dirname(os.environ["P5_ALL_DATA"]), "risk_mask.pkl"))
            active = act[(m >= 1)[None, :, :] & (act > 0)]
            phi_act = np.clip(np.log1p(active) / np.log1p(ymax), None, 1.0)
            cbar = 0.5 + 1.0 * float(phi_act.mean())  # == loss-posconst-v2 cbar
            _gs.update(cbar=cbar, s=cbar / 0.5)
            return _gs

        def _mask_loss_gscale(predicts, labels, region_mask, data_type="nyc"):
            region_mask = torch.from_numpy(region_mask).to(predicts.device)
            region_mask = region_mask / region_mask.mean()
            loss = ((labels - predicts) * region_mask) ** 2
            st = _gs_stats()
            w = torch.where(labels > 0, torch.tensor(0.5 * st["s"]),
                            torch.tensor(0.05 * st["s"]))
            return torch.mean(loss * w.to(loss.device))

        U.mask_loss = _mask_loss_gscale
        return

    if name == "loss-p5" or name.startswith("loss-p5-"):
        # P5 family: rebalance the masked loss toward
        # the population the RMSE metric actually scores (label>0 cells).
        # Upstream ratio_mask collapses to {0: 0.05, >0: 0.5} on integer counts,
        # so ~62% of loss mass sits on zero cells while accident cells are
        # under-predicted ~30% (audit F4).
        #   loss-p5            positives: 0.5 + 3.0*|label|  (aggressive)
        #   loss-p5-mild       positives: 0.5 + 1.0*|label|
        #   loss-p5-freq       mild ramp AND a per-cell weight proportional to
        #                      the cell's train-period accident frequency
        #   loss-p5-freqonly   per-cell weight only, positives stay flat 0.5
        #   loss-p5-ramp<α>    positives: 0.5 + α*|label| (generic ramp sweep)
        import lib.utils as U

        if name == "loss-p5":
            ramp, cell_w = 3.0, None
        elif name == "loss-p5-mild":
            ramp, cell_w = 1.0, None
        elif name == "loss-p5-freq":
            ramp, cell_w = 1.0, "train"
        elif name == "loss-p5-freqonly":
            ramp, cell_w = 0.0, "train"
        elif name.startswith("loss-p5-ramp"):
            ramp, cell_w = float(name.rsplit("ramp", 1)[1]), None
        else:
            raise ValueError(f"unknown variant: {name}")

        _cell_weight_cache = {}

        def _get_cell_weight(data_type):
            if data_type in _cell_weight_cache:
                return _cell_weight_cache[data_type]
            import pickle as pkl
            import numpy as _np
            path = os.environ.get("P5_ALL_DATA", "")
            if not path:
                return None
            with open(path, "rb") as f:
                data = pkl.load(f)
            risk = _np.asarray(data[:, 0], dtype=_np.float64)
            totals = risk[: int(risk.shape[0] * 0.6)].sum(0)
            w = 1.0 + totals / (totals.max() + 1e-9)  # (W,H) in [1, 2]
            _cell_weight_cache[data_type] = w.astype(_np.float32)
            return _cell_weight_cache[data_type]

        def _mask_loss_p5(predicts, labels, region_mask, data_type="nyc"):
            region_mask = torch.from_numpy(region_mask).to(predicts.device)
            region_mask = region_mask / region_mask.mean()
            loss = ((labels - predicts) * region_mask) ** 2
            ratio = torch.full_like(labels, 0.05)
            pos = labels > 0
            ratio[pos] = 0.5 + ramp * labels[pos].clamp(max=1.0)
            if cell_w == "train":
                cw = _get_cell_weight(data_type)
                if cw is not None:
                    loss = loss * torch.from_numpy(cw).to(loss.device)
            return torch.mean(loss * ratio)

        U.mask_loss = _mask_loss_p5
        return

    raise ValueError(f"unknown variant: {name}")
