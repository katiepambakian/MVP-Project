from __future__ import annotations

from .pipeline import Attrs, InputConfig, MethodConfig, OccConfig
from .refine import RefineConfig

CENTRES = dict(kind="centres", centre_mode="fps")
MARGIN = 0.012


def _m(name, **kw) -> MethodConfig:
    kw.setdefault("input", InputConfig(**CENTRES))
    if "occ" not in kw:
        kw["occ"] = OccConfig(margin=MARGIN)
    return MethodConfig(name, **kw)


def baseline() -> list:
    return [
        _m("ff_centres_fps"),
        _m("ff_centres_random", input=InputConfig("centres", "random")),
        _m("ff_centres_opaque", input=InputConfig("centres", "fps", opacity_min=0.3)),
        _m("ff_footprint", input=InputConfig("footprint")),
        _m("ff_reference", input=InputConfig("reference")),
        _m("ff_reference_raw", input=InputConfig("reference_raw")),
    ]


def track3() -> list:
    return [
        _m("gs_refine", refine=RefineConfig()),
        _m("pc_refine_surface_twosided", refine=RefineConfig(w_iou=0.0, inside_slope=1.0)),
        _m("pc_refine_surface", refine=RefineConfig(w_iou=0.0)),
        _m("oracle_occ", refine=RefineConfig(), occ=OccConfig("reference")),
        _m(
            "oracle_full",
            input=InputConfig("reference"),
            refine=RefineConfig(),
            occ=OccConfig("reference"),
        ),
        _m("gs_refine_normal", refine=RefineConfig(w_normal=0.3), surf="footprint"),
        _m("gs_refine_app", refine=RefineConfig(w_app=1.0)),
        _m("gs_refine_twosided", refine=RefineConfig(inside_slope=1.0)),
        _m("gs_refine_fpsurf", refine=RefineConfig(), surf="footprint"),
        _m("gs_refine_fpinput", input=InputConfig("footprint"), refine=RefineConfig()),
        _m("gs_refine_wsurf", refine=RefineConfig(), surf_weight="opacity"),
        _m(
            "oracle_full_raw",
            input=InputConfig("reference_raw"),
            refine=RefineConfig(),
            occ=OccConfig("reference_raw"),
        ),
    ]


def ablation() -> list:
    out = [
        _m("abl_attr_position", refine=RefineConfig(), attrs=Attrs(False, False)),
        _m("abl_attr_pos_opacity", refine=RefineConfig(), attrs=Attrs(False, True)),
        _m("abl_attr_pos_cov", refine=RefineConfig(), attrs=Attrs(True, False)),
        _m(
            "abl_occ_expected_depth",
            refine=RefineConfig(),
            occ=OccConfig(method="expected_depth", res=384),
        ),
        _m(
            "abl_occ_upper_hemisphere",
            refine=RefineConfig(),
            occ=OccConfig(margin=MARGIN, elev=(0.0, 90.0)),
        ),
        _m(
            "abl_occ_all_directions",
            refine=RefineConfig(),
            occ=OccConfig(margin=MARGIN, elev=(-90.0, 90.0)),
        ),
        _m("abl_occ_24views", refine=RefineConfig(), occ=OccConfig(margin=MARGIN, n_views=24)),
        _m("abl_iters_100", refine=RefineConfig(iters=100)),
        _m("abl_iters_300", refine=RefineConfig(iters=300)),
        _m("abl_no_deform", refine=RefineConfig(tapering=False, bending=False)),
        _m("abl_no_overlap", refine=RefineConfig(w_overlap=0.0)),
        _m("abl_no_surface", refine=RefineConfig(w_sdf=0.0)),
        _m("abl_no_prune", refine=RefineConfig(pruning=False)),
    ]

    for ck, norm in (("base", False), ("unsup_robust", True), ("robust", True)):
        out.append(_m(f"enc_{ck}_ff", ckpt=ck, normalize=norm))
        out.append(_m(f"enc_{ck}_refine", ckpt=ck, normalize=norm, refine=RefineConfig()))

    return out


def tune() -> list:
    out = []

    for m in (0.0, 0.004, 0.008, 0.012, 0.016):
        out.append(_m(f"tune_margin_{m}", refine=RefineConfig(), occ=OccConfig(margin=m)))
    for w in (0.5, 2.0):
        out.append(_m(f"tune_wsdf_{w}", refine=RefineConfig(w_sdf=w)))
    for s in (0.1, 0.3):
        out.append(_m(f"tune_inside_{s}", refine=RefineConfig(inside_slope=s)))

    for t in (0.3, 0.7):
        out.append(
            _m(f"tune_tau_{t}", refine=RefineConfig(), occ=OccConfig(margin=MARGIN, tau=t))
        )
    for k in (1, 3):
        out.append(
            _m(
                f"tune_minfree_{k}",
                refine=RefineConfig(),
                occ=OccConfig(margin=MARGIN, min_free_views=k),
            )
        )

    for wn in (0.1, 0.3, 1.0):
        out.append(_m(f"tune_normal_{wn}", refine=RefineConfig(w_normal=wn), surf="footprint"))
    for wa in (0.3, 1.0, 3.0):
        out.append(_m(f"tune_app_{wa}", refine=RefineConfig(w_app=wa)))

    out.append(_m("tune_normalize", normalize=True, refine=RefineConfig()))
    return out


GROUPS = {"baseline": baseline, "track3": track3, "ablation": ablation, "tune": tune}

CORE_ABLATION = [
    "ff_centres_fps",
    "gs_refine",
    "abl_attr_position",
    "abl_attr_pos_opacity",
    "abl_attr_pos_cov",
    "gs_refine_normal",
    "gs_refine_app",
    "abl_occ_expected_depth",
    "abl_occ_upper_hemisphere",
    "abl_occ_all_directions",
    "abl_iters_100",
    "abl_iters_300",
    "abl_no_deform",
    "abl_no_surface",
    "abl_no_prune",
    "enc_base_ff",
    "enc_base_refine",
    "enc_unsup_robust_ff",
    "enc_unsup_robust_refine",
]

PART_SET = [
    "ff_centres_fps",
    "gs_refine",
    "gs_refine_normal",
    "gs_refine_app",
    "gs_refine_twosided",
    "pc_refine_surface_twosided",
    "abl_attr_position",
    "abl_attr_pos_cov",
    "abl_iters_300",
    "abl_no_deform",
    "abl_no_prune",
    "enc_base_ff",
    "enc_base_refine",
    "enc_unsup_robust_ff",
    "enc_unsup_robust_refine",
    "ff_footprint",
]


def get(names) -> list:
    table = {c.name: c for g in GROUPS.values() for c in g()}
    return [table[n] for n in names]
