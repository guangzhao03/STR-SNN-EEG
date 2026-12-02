"""Shared journal plotting style for Chinese Computer Applications figures.

中文: 宋体 (AR PL UMing CN)
英文/数字: Times New Roman
matplotlib 3.6+ per-glyph fallback: family=[Times, Song]
"""
from __future__ import annotations

import os
from typing import Optional

import matplotlib as mpl
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties

# Colors shared by DEAP / SEED sister figures
SOP_COLOR = "#5B8DBE"
ACC_COLOR = "#1F4E79"
ENERGY_COLOR = "#D35400"
SWEET_COLOR = "#C0392B"
F1_BAR = "#A8C5DE"
ACC_BAR = "#5B8DBE"
SOP_LINE = "#1F4E79"
ECE_LINE = "#D35400"

# Panel (c) independent categorical palette (avoid orange = metric-line semantics)
L1_C = "#4C72B0"   # blue
L2_C = "#8C8C8C"   # gray
L3_C = "#55A868"   # green

BBOX = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92)

_LATIN_CANDIDATES = [
    "/usr/local/share/fonts/times/TimesNewRoman.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/local/share/fonts/liberation/LiberationSerif-Regular.ttf",
]
_CJK_CANDIDATES = [
    "/usr/local/share/fonts/song/ARPLUMingCN.ttf",
    "/usr/local/share/fonts/song/uming.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/local/share/fonts/noto/NotoSerifCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]

_LATIN_PATH: Optional[str] = None
_CJK_PATH: Optional[str] = None
_FP_LATIN: Optional[FontProperties] = None
_FP_CJK: Optional[FontProperties] = None
_FP_MIXED: Optional[FontProperties] = None
_LATIN_NAME = "Times New Roman"
_CJK_NAME = "AR PL UMing CN"


def _first_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def setup_journal_fonts():
    """Register Times + Song and enable bilingual fallback."""
    global _LATIN_PATH, _CJK_PATH, _FP_LATIN, _FP_CJK, _FP_MIXED
    global _LATIN_NAME, _CJK_NAME

    _LATIN_PATH = _first_existing(_LATIN_CANDIDATES)
    _CJK_PATH = _first_existing(_CJK_CANDIDATES)

    for p in (_LATIN_PATH, _CJK_PATH):
        if p:
            try:
                fm.fontManager.addfont(p)
            except Exception:
                pass

    if _LATIN_PATH:
        _FP_LATIN = FontProperties(fname=_LATIN_PATH)
        _LATIN_NAME = _FP_LATIN.get_name()
    if _CJK_PATH:
        _FP_CJK = FontProperties(fname=_CJK_PATH)
        _CJK_NAME = _FP_CJK.get_name()

    # Mixed: Times first for Latin/digits, Song fallback for 汉字
    # Requires matplotlib >= 3.6 font fallback (available in 3.10 here).
    if _LATIN_PATH and _CJK_PATH:
        _FP_MIXED = FontProperties(family=[_LATIN_NAME, _CJK_NAME])
    elif _CJK_PATH:
        _FP_MIXED = FontProperties(fname=_CJK_PATH)
    elif _LATIN_PATH:
        _FP_MIXED = FontProperties(fname=_LATIN_PATH)

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [_LATIN_NAME, _CJK_NAME, "Liberation Serif", "DejaVu Serif", "serif"],
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "stix",
        }
    )
    print(f"Fonts: latin={_LATIN_NAME} ({_LATIN_PATH}) | cjk={_CJK_NAME} ({_CJK_PATH})")
    return _FP_MIXED


def fp_text() -> Optional[FontProperties]:
    """Mixed Chinese + English/digits (Times + Song fallback)."""
    if _FP_MIXED is None:
        setup_journal_fonts()
    return _FP_MIXED


def fp_latin() -> Optional[FontProperties]:
    """English/digits only: Times New Roman."""
    if _FP_LATIN is None:
        setup_journal_fonts()
    return _FP_LATIN or _FP_MIXED


def fp_cjk() -> Optional[FontProperties]:
    """Chinese Song only."""
    if _FP_CJK is None:
        setup_journal_fonts()
    return _FP_CJK or _FP_MIXED


def apply_axis_font(ax, fp: Optional[FontProperties] = None):
    """Apply journal font to axis labels/ticks/title."""
    fp = fp or fp_text()
    if fp is None:
        return
    ax.xaxis.label.set_fontproperties(fp)
    ax.yaxis.label.set_fontproperties(fp)
    if ax.get_title():
        ax.title.set_fontproperties(fp)
    # Tick labels: numbers -> Times; mixed (含中文) -> bilingual
    fp_num = fp_latin() or fp
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        txt = lab.get_text()
        if txt and any("\u4e00" <= ch <= "\u9fff" for ch in txt):
            lab.set_fontproperties(fp)
        else:
            lab.set_fontproperties(fp_num)


def _flatten_svg_for_office(svg_path: str) -> None:
    """Inline text-glyph <use href="#Font-XXXX"> for WPS/Word compatibility.

    Matplotlib embeds CJK/Latin as nested <defs>+<use>. WPS often fails to paint
    those Chinese glyph paths (empty boxes). Hatch/clip <use> are left untouched.
    """
    import copy
    import re
    import xml.etree.ElementTree as ET

    SVG_NS = "http://www.w3.org/2000/svg"
    XLINK_NS = "http://www.w3.org/1999/xlink"
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)

    # Matplotlib glyph ids look like TimesNewRomanPSMT-4d / UMingCN-5fae
    glyph_id_re = re.compile(
        r"^(TimesNewRoman|Liberation|DejaVu|UMing|Noto|ARPL|WenQuanYi|SimSun|Song)[A-Za-z0-9]*-[0-9a-fA-F]+$"
    )

    tree = ET.parse(svg_path)
    root = tree.getroot()

    def _local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1] if "}" in tag else tag

    def _href(el) -> str:
        h = el.attrib.get(f"{{{XLINK_NS}}}href") or el.attrib.get("href") or ""
        return h[1:] if h.startswith("#") else h

    # parent map
    parent = {c: p for p in root.iter() for c in p}

    id_map = {}
    for el in root.iter():
        eid = el.attrib.get("id")
        if eid and _local(el.tag) == "path":
            id_map[eid] = el

    n_flat = 0
    for use in [el for el in root.iter() if _local(el.tag) == "use"]:
        href = _href(use)
        if not href or href not in id_map:
            continue
        if not glyph_id_re.match(href):
            continue
        target = id_map[href]
        p = parent.get(use)
        if p is None:
            continue

        use_tf = use.attrib.get("transform", "")
        x, y = use.attrib.get("x"), use.attrib.get("y")
        if x or y:
            use_tf = f"translate({x or 0} {y or 0}) {use_tf}".strip()

        wrapper = ET.Element(f"{{{SVG_NS}}}g")
        if use_tf:
            wrapper.set("transform", use_tf)
        clone = copy.deepcopy(target)
        clone.attrib.pop("id", None)
        # ensure fill inherits like <use> would (matplotlib glyphs are fill paths)
        if "style" not in clone.attrib and "style" in use.attrib:
            clone.set("style", use.attrib["style"])
        elif "style" not in clone.attrib:
            clone.set("style", "fill: #000000; stroke: none")
        wrapper.append(clone)

        idx = list(p).index(use)
        p.insert(idx, wrapper)
        p.remove(use)
        n_flat += 1

    # Remove glyph-only nested defs (keep clipPath / hatch pattern defs)
    parent = {c: p for p in root.iter() for c in p}
    for defs in [el for el in root.iter() if _local(el.tag) == "defs"]:
        kids = list(defs)
        if kids and all(
            _local(k.tag) == "path" and glyph_id_re.match(k.attrib.get("id", "") or "")
            for k in kids
        ):
            p = parent.get(defs)
            if p is not None:
                p.remove(defs)

    tree.write(svg_path, encoding="utf-8", xml_declaration=True)
    print(f"  SVG flatten: inlined {n_flat} glyph uses")


def _strip_svg_patterns(svg_path: str) -> None:
    """Remove SVG <pattern> fills that WPS paints as a black mesh over twin axes."""
    import re
    from pathlib import Path

    text = Path(svg_path).read_text(encoding="utf-8")
    # Drop pattern definitions
    text2 = re.sub(r"<pattern\b[\s\S]*?</pattern>\s*", "", text)
    # Replace fill:url(#...) with none so only solid fill on same element remains;
    # matplotlib usually writes fill:#RRGGBB;fill:url(#...); — keep the solid color.
    text2 = re.sub(r"fill:\s*url\([^)]+\)\s*;?", "", text2)
    # Remove orphan hatch pattern <use> inside clipped groups (optional cleanup)
    n_pat = text.count("<pattern")
    Path(svg_path).write_text(text2, encoding="utf-8")
    print(f"  SVG patterns removed: {n_pat}")


def _clear_hatches(fig):
    """Snapshot and clear patch hatches (WPS cannot render matplotlib hatch SVG)."""
    saved = []
    for ax in fig.axes:
        for patch in list(ax.patches):
            saved.append((patch, patch.get_hatch()))
            patch.set_hatch(None)
        # legend handles may be separate fancybox patches
        leg = ax.get_legend()
        if leg is not None:
            for h in leg.legend_handles:
                if hasattr(h, "get_hatch") and hasattr(h, "set_hatch"):
                    saved.append((h, h.get_hatch()))
                    h.set_hatch(None)
    return saved


def _restore_hatches(saved):
    for patch, hatch in saved:
        try:
            patch.set_hatch(hatch)
        except Exception:
            pass


def save_figure(fig, stem: str, pad_inches: float = 0.15):
    # path: outline text — required for Office; still needs flatten for WPS CJK
    mpl.rcParams["svg.fonttype"] = "path"
    for ext, kwargs in (
        (".svg", {}),
        (".pdf", {}),
        (".png", {"dpi": 300}),
        (".jpg", {"dpi": 300, "pil_kwargs": {"quality": 95}}),
    ):
        path = stem + ext
        hatch_state = None
        if ext == ".svg":
            # WPS mis-renders hatch <pattern> as dense black mesh on twin-axis panels
            hatch_state = _clear_hatches(fig)
        fig.savefig(path, bbox_inches="tight", pad_inches=pad_inches, **kwargs)
        if hatch_state is not None:
            _restore_hatches(hatch_state)
        if ext == ".svg":
            try:
                _flatten_svg_for_office(path)
                _strip_svg_patterns(path)
                print(f"Saved: {path} (WPS-safe)")
            except Exception as e:
                print(f"Saved: {path} (postprocess failed: {e})")
        else:
            print(f"Saved: {path}")
