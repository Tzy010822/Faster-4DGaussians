import os


def opt_enabled(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


OPT_GPU_CAMERAS = opt_enabled("OPT_GPU_CAMERAS")
OPT_NO_SYNC_LOOP = opt_enabled("OPT_NO_SYNC_LOOP")
OPT_CLEAN_DEFORM = opt_enabled("OPT_CLEAN_DEFORM")
OPT_FUSED_ADAM = opt_enabled("OPT_FUSED_ADAM")
OPT_FUSED_HEXPLANE = opt_enabled("OPT_FUSED_HEXPLANE")
OPT_FUSED_REGULATION = opt_enabled("OPT_FUSED_REGULATION")
OPT_MEGA_ADAM = opt_enabled("OPT_MEGA_ADAM")
OPT_DEFORM_MLP = opt_enabled("OPT_DEFORM_MLP")
OPT_MLP_TF32 = opt_enabled("OPT_MLP_TF32")
OPT_FAST_RASTER = opt_enabled("OPT_FAST_RASTER")
OPT_FUSED_TAIL = opt_enabled("OPT_FUSED_TAIL")
OPT_ZERO_COPY_SH = opt_enabled("OPT_ZERO_COPY_SH")
OPT_FAST_RASTER_V2 = opt_enabled("OPT_FAST_RASTER_V2")
OPT_RASTER_FAST_EXP = opt_enabled("OPT_RASTER_FAST_EXP")
OPT_FAST_RASTER_V3 = opt_enabled("OPT_FAST_RASTER_V3")
OPT_FUSED_PIPELINE = opt_enabled("OPT_FUSED_PIPELINE")
OPT_FUSED_HEXPLANE_V3 = opt_enabled("OPT_FUSED_HEXPLANE_V3")
OPT_CPP_AUTOGRAD = opt_enabled("OPT_CPP_AUTOGRAD")
OPT_FAST_RASTER_V4 = opt_enabled("OPT_FAST_RASTER_V4")
OPT_HEXPLANE_BWD_V4 = opt_enabled("OPT_HEXPLANE_BWD_V4")
OPT_DIRECT_GRAD = opt_enabled("OPT_DIRECT_GRAD")
OPT_FAST_RASTER_V5 = opt_enabled("OPT_FAST_RASTER_V5")
OPT_FUSED_MLP_TC = opt_enabled("OPT_FUSED_MLP_TC")

if OPT_DIRECT_GRAD:
    import torch
    if hasattr(torch.autograd, "set_multithreading_enabled"):
        torch.autograd.set_multithreading_enabled(False)
