import sys, time, torch
sys.path.insert(0, "/content/4dgs_gen/opt")
from scene.hexplane import HexPlaneField, normalize_aabb, interpolate_ms_features
from scene import _fused_hexplane as ext

torch.manual_seed(42)
cfg = {"grid_dimensions": 2, "input_coordinate_dim": 4, "output_coordinate_dim": 16, "resolution": [64, 64, 64, 150]}
hp = HexPlaneField(bounds=1.6, planeconfig=cfg, multires=[1, 2, 4]).cuda()
hp.set_aabb([12.78, 8.93, 22.48], [-16.98, -13.96, 6.83])
hp.aabb = torch.nn.Parameter(hp.aabb.cuda(), requires_grad=False)
with torch.no_grad():
    for sc in hp.grids:
        for g in sc:
            g.uniform_(0.1, 0.9)

for N in [69124, 142021]:
    pts = (torch.rand(N, 3, device="cuda") * 24.0 - 10.0).requires_grad_(True)
    go = torch.randn(N, 48, device="cuda")
    for t_val in [0.0, 0.373, 1.0]:
        pts_ref = pts.detach().clone().requires_grad_(True)
        grids_ref = [g.detach().clone().requires_grad_(True) for sc in hp.grids for g in sc]
        ms_ref = [grids_ref[s*6:(s+1)*6] for s in range(3)]
        t_ten = torch.full((N, 1), t_val, device="cuda", dtype=torch.float32)
        p_norm = normalize_aabb(pts_ref, hp.aabb)
        out_ref = interpolate_ms_features(torch.cat((p_norm, t_ten), dim=-1), ms_ref, 2, True, None)
        out_ref.backward(go)

        grids_opt = [g.detach().clone().requires_grad_(True) for sc in hp.grids for g in sc]
        dims_flat = []
        for s in range(3):
            sc = grids_opt[s*6:(s+1)*6]
            dims_flat.extend([int(sc[0].shape[3]), int(sc[0].shape[2]), int(sc[1].shape[2]), int(sc[2].shape[2])])
        out_opt, saved_buf = ext.fused_hexplane_forward_v3(pts.detach(), hp.aabb, t_val, grids_opt)
        bwd_opt = ext.fused_hexplane_backward_v3(go, pts.detach(), hp.aabb, t_val, dims_flat, saved_buf)

        fwd_err = (out_opt - out_ref).abs().max().item()
        pts_err = (bwd_opt[0] - pts_ref.grad).abs().max().item()
        pts_rel = (bwd_opt[0] - pts_ref.grad).norm().item() / (pts_ref.grad.norm().item() + 1e-12)
        max_g_err = max((bwd_opt[1+i] - grids_ref[i].grad).abs().max().item() for i in range(18))
        max_g_rel = max((bwd_opt[1+i] - grids_ref[i].grad).norm().item() / (grids_ref[i].grad.norm().item() + 1e-12) for i in range(18))
        print(f"PARITY N={N} t={t_val:.3f}: fwd_max={fwd_err:.2e} pts_max={pts_err:.2e} pts_rel={pts_rel:.2e} grid_max={max_g_err:.2e} grid_rel={max_g_rel:.2e}", flush=True)
        assert fwd_err < 1e-5 and pts_rel < 1e-4 and max_g_rel < 1e-4

    grids_opt = [g.detach().clone().requires_grad_(True) for sc in hp.grids for g in sc]
    dims_flat = []
    for s in range(3):
        sc = grids_opt[s*6:(s+1)*6]
        dims_flat.extend([int(sc[0].shape[3]), int(sc[0].shape[2]), int(sc[1].shape[2]), int(sc[2].shape[2])])
    pts_d = pts.detach().clone()
    t_ten = torch.full((N, 1), 0.373, device="cuda")

    for _ in range(5):
        pts_r = pts_d.clone().requires_grad_(True)
        gr_r = [g.detach().clone().requires_grad_(True) for g in grids_opt]
        ms_r = [gr_r[s*6:(s+1)*6] for s in range(3)]
        o = interpolate_ms_features(torch.cat((normalize_aabb(pts_r, hp.aabb), t_ten), dim=-1), ms_r, 2, True, None)
        o.backward(go)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        pts_r = pts_d.clone().requires_grad_(True)
        gr_r = [g.detach().clone().requires_grad_(True) for g in grids_opt]
        ms_r = [gr_r[s*6:(s+1)*6] for s in range(3)]
        o = interpolate_ms_features(torch.cat((normalize_aabb(pts_r, hp.aabb), t_ten), dim=-1), ms_r, 2, True, None)
        o.backward(go)
    torch.cuda.synchronize()
    ms_ref = (time.perf_counter() - t0) * 1000.0 / 20.0

    for _ in range(10):
        o, sb = ext.fused_hexplane_forward_v3(pts_d, hp.aabb, 0.373, grids_opt)
        _ = ext.fused_hexplane_backward_v3(go, pts_d, hp.aabb, 0.373, dims_flat, sb)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        o, sb = ext.fused_hexplane_forward_v3(pts_d, hp.aabb, 0.373, grids_opt)
        _ = ext.fused_hexplane_backward_v3(go, pts_d, hp.aabb, 0.373, dims_flat, sb)
    torch.cuda.synchronize()
    ms_opt = (time.perf_counter() - t0) * 1000.0 / 50.0
    print(f"BENCH N={N}: PyTorch={ms_ref:.3f} ms vs FusedC16={ms_opt:.3f} ms => {ms_ref/ms_opt:.2f}x", flush=True)
