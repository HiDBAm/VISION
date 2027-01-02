"""Colourways (variants) of native components: hoodies, capes, hair ...

    "new_components": [{"key": "purple_hoodie", "name": "Purple hoodie", "component": "dbi_spiderman_wrestler_cloth",
                        "base": "charactermesh__dbi_spiderman_wrestler_cloth__default__body__body__version_02"}],
    "new_outfits": [{"key": "purple", "base": "SpiderMan_06_Wrestler",
                     "native_components": {"include": ["*"]},
                     "native_colourways": {"dbi_spiderman_wrestler_cloth": "purple_hoodie",
                         "dbi_spiderman_wrestler_shorts":
                             "charactermesh__dbi_spiderman_wrestler_shorts__default__body__body__version_02"}}]

``new_components`` adds colourways: each is a copy of ``base`` under a DRM name and root DTP id of its own, and a
``targets`` entry for that name (the build log prints it) changes its textures and materials.
``native_colourways`` says what each component of a new outfit wears: the key of a new component of the same mod, or
the DRM name of one of the game's own colourways, which is used as it is.  Not listed: what the outfit it starts from
wears.

Which colourways a component has, and which outfit wears which, is stored in files that every mod shares,
so no mod ships them: the mod manager merges the declarations of all enabled mods into its own archive.

Layouts (Steam 2.8.2; every shipped component with a colourway table was read with them):
* component DRM ``dbi_*``: a costume table and an appearance table built like the heroes' own.  A colourway
  is one entry at the same position in three lists: the table's {root DTP id, DRM name, colourway name},
  the part object's {name, number} and the appearance entry's numbers.  A number only has to be unique
  within its component.
* hero table (globalplayablecharacterdata 1133877): per hero, one entry per component with rules
  "owner costume (and colourway) -> component costume + colourway".  The first rule that holds wins, else the
  entry's default.  A component without an entry follows the owner's colourway index by itself.
"""
from __future__ import annotations

import copy
import re
import struct
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from ..formats.dtp import DTP
from . import api, custom, modbuild

# mesh DRM of a new outfit -> the colourway DRM whose materials it starts with (newoutfits.add_aliases)
LOOKS: Dict[str, str] = {}

DTP_TYPE, MATERIAL = 7, 10
HERO_DRM, HERO_DTP = "globalplayablecharacterdata", 1133877
HERO_REC, OUTFIT_REF, ENTRY_REC, RULE_REC, COND_REC = 0x248, 0xB8, 0x38, 0x18, 0x10
COSTUME_REC, MESH_REC, APPEARANCE_REC = 0x18, 0x28, 0x38
ID_FILL, U16_FILL = b"\x0f\xd0\x0f\xd0\0\0\0\0", b"\x0f\xd0"        # what the game's files hold under a relocation
MAX_NAME = 116               # longest new DRM name seen working in game
# (name, number) pairs the game uses itself; 155 is the one proven in game for an added colourway
NAMES = (("Version_05", 155), ("Version_06", 156), ("Version_07", 330), ("Version_08", 3641), ("Version_09", 3642),
         ("Version_10", 3646), ("Version_02", 152), ("Version_03", 153), ("Version_04", 154))
SPARE_NUMBER = 0xE000        # more colourways than that on one component: numbers the game does not use


class ColourwayError(ValueError):
    pass


def _bare(drm: str) -> str:
    return drm.replace("/", "\\").split("\\")[-1].lower().removesuffix(".drm")


# ------------------------------------------------------------------------------ component tables
class Component:
    """The two tables of one ``dbi_*`` component that list its colourways."""

    def __init__(self, fs, name: str, exclude: Iterable[str] = api.MERGED_LABELS):
        self.name = _bare(name)
        e = api.active_entry(fs, self.name, exclude_labels=tuple(exclude))
        self.manifest = fs.manifest(e)
        tables, looks = [], []
        for a in fs.assets(self.manifest, e.name):
            if a.res_type != DTP_TYPE or not a.parts[0].ref_size or a.parts[0].sub_type not in (0, 109):
                continue
            try:
                d = DTP(a.parts[0].load())
                if a.parts[0].sub_type == 0:
                    got = self._costumes(d)
                    if got:
                        tables.append((a.res_id, d, got))
                else:
                    got = self._appearances(d)
                    if got:
                        looks.append((a.res_id, d, got))
            except (ValueError, KeyError, struct.error, IndexError):
                continue                                  # some other kind of resource
        if len(tables) != 1 or len(looks) != 1:
            raise ColourwayError(f"native component '{self.name}' has no colourway table: the game cannot show it in "
                                 f"other colours")
        (self.table_id, self.table, self.meshes), (self.look_id, self.look, self.looks) = tables[0], looks[0]
        if len(self.meshes) != len(self.looks):
            raise ColourwayError(f"native component '{self.name}': its two tables list a different number of costumes")
        self.vanilla = [len(self.colourways(c)) for c in range(len(self.meshes))]

    @staticmethod
    def _costumes(d: DTP) -> Optional[List[int]]:
        """Offset of each costume's mesh record {root id, DRM name, +0x10 colourways, +0x18 count}."""
        P = d.ptrs
        arr = P.get(0)
        if arr is None or len(d.body) < 12:
            return None
        n = d.u32(8)
        if not 0 < n <= 64 or arr + COSTUME_REC * n > len(d.body):
            return None
        out = []
        for k in range(n):
            parts = P.get(arr + COSTUME_REC * k)
            if parts is None or d.u32(arr + COSTUME_REC * k + 8) != 1 or d.u32(parts + 8) != 1:
                return None                               # every shipped component: one part with one mesh
            mesh = P.get(parts)
            if mesh is None or not (d.cstr(P.get(mesh + 8)) or "").lower().startswith("charactermesh__"):
                return None
            out.append(mesh)
        return out

    @staticmethod
    def _appearances(d: DTP) -> Optional[List[Tuple[int, int]]]:
        """Per costume (appearance entry {numbers, +8 count}, part object {+0x10 names, +0x18 count})."""
        P = d.ptrs
        arr = P.get(0x10)
        if arr is None or len(d.body) < 0x1C:
            return None
        n = d.u32(0x18)
        if not 0 < n <= 64 or arr + APPEARANCE_REC * n > len(d.body):
            return None
        out = []
        for k in range(n):
            ent = arr + APPEARANCE_REC * k
            parts = P.get(ent + 0x10)
            if parts is None or d.u32(ent + 0x18) != 1 or not d.cstr(P.get(ent + 0x30)):
                return None
            obj = P.get(parts + 8)
            if obj is None:
                return None
            out.append((ent, obj))
        return out

    def default(self, costume: int) -> str:
        mesh = self.meshes[costume]
        return _bare(self.table.cstr(self.table.ptrs[mesh + 8]))

    def colourways(self, costume: int) -> List[Tuple[int, str, str, int]]:
        """[(root DTP id, DRM name, colourway name, number)] in the game's order."""
        t, l = self.table, self.look
        tp, lp, ids, nums = t.ptrs, l.ptrs, t.ids, l.u16s
        mesh, (ent, obj) = self.meshes[costume], self.looks[costume]
        n = t.u32(mesh + 0x18)
        if not (n == l.u32(obj + 0x18) == l.u32(ent + 8)):
            raise ColourwayError(f"native component '{self.name}': its colourway lists have different lengths")
        out = []
        for k in range(n):
            row, nam, num = tp[mesh + 0x10] + 24 * k, lp[obj + 0x10] + 16 * k, lp[ent] + 2 * k
            if nums.get(nam + 8) != nums.get(num):
                raise ColourwayError(f"native component '{self.name}': its colourway lists are in a different order")
            out.append((ids.get(row), _bare(t.cstr(tp[row + 8])), l.cstr(lp[nam]), nums[num]))
        return out

    def find(self, drm: str) -> int:
        """The costume whose default look or colourway is the DRM ``drm``."""
        want, known = _bare(drm), []
        for c in range(len(self.meshes)):
            have = [self.default(c)] + [x[1] for x in self.colourways(c)]
            if want in have:
                return c
            known += have
        raise ColourwayError(f"native component '{self.name}' has no colourway '{want}'; it has: {', '.join(known)}")

    def index(self, drm: str) -> Tuple[int, int]:
        """(costume, colourway index) of a look the component has; -1 is the costume's default look."""
        c, want = self.find(drm), _bare(drm)
        return c, next((k for k, x in enumerate(self.colourways(c)) if x[1] == want), -1)

    def look_at(self, costume: int, index: int) -> Optional[str]:
        """DRM name of a (costume, colourway index), as the game's rules give it; None: no such costume."""
        if not 0 <= costume < len(self.meshes):
            return None
        have = self.colourways(costume)
        return have[index][1] if 0 <= index < len(have) else self.default(costume)

    def add(self, costume: int, root_id: int, drm: str) -> int:
        """Append a colourway; returns its index (what a rule's component colourway refers to)."""
        have = self.colourways(costume)
        names, numbers = {x[2].lower() for x in have}, {x[3] for x in have}
        free = next(((n, v) for n, v in NAMES if n.lower() not in names and v not in numbers), None)
        if free is None:
            v = next(v for v in range(SPARE_NUMBER, 0xFFFF) if v not in numbers)
            free = (f"Version_{v}", v)
        name, number = free
        mesh, (ent, obj) = self.meshes[costume], self.looks[costume]
        t, l = self.table, self.look
        row = _grow(t, mesh + 0x10, mesh + 0x18, ID_FILL + bytes(16))
        t.set_id(row, root_id)
        t.set_ptr(row + 8, t.add_string(drm))
        t.set_ptr(row + 16, t.add_string(name))
        row = _grow(l, obj + 0x10, obj + 0x18, bytes(8) + U16_FILL + bytes(6))
        l.set_ptr(row, l.add_string(name))
        l.set_u16(row + 8, number)
        l.set_u16(_grow(l, ent, ent + 8, U16_FILL), number)
        return len(have)

    def override(self) -> modbuild.Override:
        reps = [modbuild.Replacement(DTP_TYPE, i, d.serialize(), 0, what, ref_size=d.new_ref_size)
                for i, d, what in ((self.table_id, self.table, "component colourways"),
                                   (self.look_id, self.look, "component colourway names"))]
        return modbuild.Override(self.name, copy.deepcopy(self.manifest), reps)


def _grow(d: DTP, ptr_loc: int, count_loc: int, element: bytes) -> int:
    """Append ``element`` to the array at ``ptr_loc`` (which may be empty, with no pointer yet): the array
    moves to the end of the body with its relocations.  Returns the new element's offset."""
    n, size, arr = d.u32(count_loc), len(element), d.ptrs.get(ptr_loc)
    if n and arr is None:
        raise ColourwayError("array without a pointer")
    dst = d.append((bytes(d.body[arr:arr + size * n]) if n else b"") + element, 16)
    if n:
        d.copy_relocs(arr, size * n, dst)
    d.respoint(ptr_loc, dst)
    d.set_u32(count_loc, n + 1)
    return dst + size * n


def _shipped(fs, drm: str, exclude: Iterable[str]) -> bool:
    """False for the few looks a component's table names but no archive has (dbi_hulk_zealous_necklace ...)."""
    try:
        return api.active_entry(fs, drm, exclude_labels=tuple(exclude)) is not None
    except FileNotFoundError:
        return False


def choices(fs, component: str, obj: Optional[int] = None, exclude: Iterable[str] = api.MERGED_LABELS,
            worn: Dict[Tuple[int, int], List[str]] = {}) -> List[Tuple[str, str, List[str]]]:
    """[(label, DRM, worn by)]: every look of ``component``.  Empty: the game cannot show it in other colours.

    ``obj``: its GameObject id; then also empty when a new colourway of it would be refused (see ``merge``).
    ``worn``: outfit names per (costume, colourway index) of the component (newoutfits.component_looks)."""
    try:
        c = Component(fs, component, exclude)
        if obj is not None and len(c.meshes) > 1:
            rules = HeroRules(fs)
            if not any(obj in rules.entries(rec) for rec in set(rules.hero.values())):
                return []
        out = []
        for k in range(len(c.meshes)):
            default = c.default(k)
            part = default.split("__")[2] if len(c.meshes) > 1 and default.count("__") > 2 else ""
            for i, (label, drm) in enumerate([("Default", default)] + [(x[2] or x[1], x[1]) for x in c.colourways(k)]):
                if drm not in (x[1] for x in out) and _shipped(fs, drm, exclude):
                    out.append((f"{part}: {label}" if part else label, drm, list(worn.get((k, i - 1), ()))))
        return out
    except (ColourwayError, FileNotFoundError):
        return []


# ------------------------------------------------------------------------------ declaration
def mesh_name(base: str, component: str, token: str, tag: str) -> str:
    """Name of the new colourway DRM: ``base`` with the outfit's token in place of the costume part."""
    m = re.fullmatch(r"charactermesh__" + re.escape(component) + r"__(.+?)__(.+)", base)
    if not m:
        raise ColourwayError(f"colourway name not understood: {base}")
    name = f"charactermesh__{component}__{token}__{m.group(2)}"
    if len(name) > MAX_NAME:                              # keep the start readable, the tag keeps it unique
        room = max(0, len(token) - (len(name) - MAX_NAME) - len(tag) - 1)
        name = f"charactermesh__{component}__{token[:room].rstrip('_')}_{tag}__{m.group(2)}"
    return name


def new_component(mod: str, entry: dict, new_id: Callable[[str], int]) -> dict:
    """One ``new_components`` entry -> {key, component, base, mesh, package_id}.  Reads no game file."""
    key = re.sub(r"[^a-z0-9]+", "_", str(entry.get("key") or "").lower()).strip("_")
    comp, base = _bare(str(entry.get("component") or "")), _bare(str(entry.get("base") or ""))
    if not key or not comp or not base:
        raise ColourwayError("new_components: every entry needs key, component and base")
    pid = new_id(key)
    return {"key": key, "component": comp, "base": base, "package_id": pid,
            "mesh": mesh_name(base, comp, f"{mod}_{key}", f"{pid:x}")}


def resolve_new(fs, mod: str, declared, new_id: Callable[[str], int],
                exclude: Iterable[str] = api.MERGED_LABELS) -> List[dict]:
    """The mod's ``new_components``, checked against the game's tables."""
    if not isinstance(declared, list) or not all(isinstance(x, dict) for x in declared):
        raise ColourwayError("new_components must be a list of objects")
    out = []
    for entry in declared:
        nc = new_component(mod, entry, new_id)
        for x in out:
            if x["key"] == nc["key"] or x["package_id"] == nc["package_id"]:
                raise ColourwayError(f"new_components: '{x['key']}' and '{nc['key']}' have the same "
                                     f"{'key' if x['key'] == nc['key'] else 'id'}; give one another key")
        try:
            Component(fs, nc["component"], exclude).find(nc["base"])
        except ColourwayError as x:
            raise ColourwayError(f"new component '{nc['key']}': {x}")
        out.append(nc)
    return out


def resolve(fs, declared, inherited: Dict[str, int], new: Iterable[dict] = (),
            exclude: Iterable[str] = api.MERGED_LABELS) -> List[dict]:
    """``native_colourways`` of one outfit -> [{component, object, base, mesh, package_id}].

    ``inherited``: the components the outfit spawns, DRM name -> GameObject id; ``new``: the mod's new components.
    One of the game's own colourways has no ``mesh`` and ``package_id`` 0."""
    if not isinstance(declared, dict):
        raise ColourwayError("native_colourways must be an object: component name -> key of a new component, or the "
                             "DRM name of one of the game's colourways")
    out = []
    for comp, want in declared.items():
        comp, want = _bare(str(comp)), str(want or "").strip()
        if any(x["component"] == comp for x in out):
            raise ColourwayError(f"native_colourways lists '{comp}' twice")
        if comp not in inherited:
            raise ColourwayError(f"native_colourways: '{comp}' is not one of the outfit's native_components "
                                 f"({', '.join(sorted(inherited)) or 'it has none; set native_components first'})")
        own = next((x for x in new if x["key"] == want.lower()), None)
        if own is not None:
            if own["component"] != comp:
                raise ColourwayError(f"native_colourways: new component '{want}' is a colourway of "
                                     f"'{own['component']}', not of '{comp}'")
            row = {k: own[k] for k in ("base", "mesh", "package_id")}
        elif _bare(want).startswith("charactermesh__"):
            Component(fs, comp, exclude).find(want)
            row = {"base": _bare(want), "mesh": "", "package_id": 0}
        else:
            raise ColourwayError(f"native_colourways: '{comp}': the mod has no new component '{want}'")
        out.append({"component": comp, "object": inherited[comp], **row})
    return out


# ------------------------------------------------------------------------------ the mod's own DRM
def _root(fs, manifest, owner: str):
    k = manifest.main_index
    if k >= len(manifest.ids):
        raise ColourwayError(f"{owner}: no root resource")
    i = manifest.ids[k]
    a = next(a for a in fs.assets(manifest, owner) if (a.res_type, a.res_id) == (i.res_type, i.res_id))
    return i, DTP(a.parts[0].load())


def _material_lists(d: DTP) -> Tuple[int, List[Optional[int]], List[Optional[int]]]:
    """(offset of the base list, base materials, replacements).  The replacement list is empty or as long as
    the base list; None = that material is kept."""
    P, X = d.ptrs, d.externals
    def read(ptr_loc):
        arr, n = P.get(ptr_loc), d.u32(ptr_loc + 8)
        if arr is None or arr + 8 * n > len(d.body):
            raise ColourwayError("colourway root: material list not found")
        return arr, [X[arr + 8 * k][1] if X.get(arr + 8 * k, (0,))[0] == MATERIAL else None for k in range(n)]
    at, base = read(0x30)
    _at, repl = read(0x48)
    if None in base or len(repl) not in (0, len(base)):
        raise ColourwayError("colourway root: material lists not understood")
    return at, base, repl or [None] * len(base)


def materials(fs, manifest, owner: str) -> List[int]:
    """The materials a colourway DRM shows: its replacements, else the model's own."""
    _i, d = _root(fs, manifest, owner)
    _at, base, repl = _material_lists(d)
    return [r or b for b, r in zip(base, repl)]


def slot_materials(fs, manifest, owner: str, header: Iterable[int]) -> List[int]:
    """What a colourway shows in each slot of its model, whose header lists the materials ``header``.  By id: some
    colourways list more or fewer materials than the header."""
    _i, d = _root(fs, manifest, owner)
    _at, base, repl = _material_lists(d)
    shows = {b: r or b for b, r in zip(base, repl)}
    return [shows.get(h, h) for h in header]


def has_own_list(fs, manifest, owner: str, drm: str) -> bool:
    """Whether ``drm`` (``owner``: its name in the archive) is a colourway, other than the default, of a component
    or an outfit.  What it shows is then changed in its root resource: an edit of the model header's list, which all
    colourways share under one id, would not show.  The default looks are edited in the header, like any model."""
    bare = _bare(api.ALIASES.get(_bare(drm), drm))
    if not bare.startswith("charactermesh__") or bare.startswith("charactermesh__wp_") or bare.endswith("__default"):
        return False
    try:
        _i, d = _root(fs, manifest, owner)
        _at, _base, repl = _material_lists(d)
        return bare.startswith("charactermesh__dbi_") or any(repl)      # an outfit's own list, if it uses it
    except (ColourwayError, StopIteration, ValueError, KeyError, struct.error, IndexError):
        return False


def look_swaps(fs, drm: str, header: Iterable[int], exclude: Iterable[str] = api.MERGED_LABELS) -> Dict[int, int]:
    """{material of the model header: what the new outfit ``drm`` shows instead}, when it starts from a colourway."""
    look = LOOKS.get(_bare(drm))
    if not look:
        return {}
    e = api.active_entry(fs, look, exclude_labels=tuple(exclude))
    header = list(header)
    return {h: s for h, s in zip(header, slot_materials(fs, fs.manifest(e), e.name, header)) if h != s}


def swap_materials(fs, manifest, owner: str, swaps: Dict[int, int]) -> modbuild.Replacement:
    """The colourway's root with ``swaps`` (shown material -> new one) in its replacement list.

    The model header is left alone: every colourway of the component shares it under one id."""
    ident, d = _root(fs, manifest, owner)
    at, base, repl = _material_lists(d)
    new = [swaps.get(r or b, r) for b, r in zip(base, repl)]
    dst = d.clone(at, 8 * len(base))
    for k, r in enumerate(new):
        loc = dst + 8 * k
        d.slots[2] = [(p, i) for p, i in d.slots[2] if (p & 0x1FFFFFF) * d.ext_scale != loc]
        if r is None:
            d.body[loc:loc + 8] = bytes(8)
        else:
            d.slots[2].append((MATERIAL << 25 | loc // d.ext_scale, r))
    d.respoint(0x48, dst)
    d.set_u32(0x50, len(new))
    if _material_lists(DTP(d.serialize()))[2] != new:
        raise ColourwayError(f"{owner}: the material list could not be rewritten")
    return modbuild.Replacement(ident.res_type, ident.res_id, d.serialize(), 0, "colourway materials",
                                ref_size=d.new_ref_size)


def check_target(drm: str, t: dict) -> None:
    """A new colourway shares its model with the game's, so its target can only change textures and materials."""
    bad = [k for k in ("model", "face_edit", "face_replace", "part_slots", "add_materials") if t.get(k)]
    for r in t.get("replace") or []:
        if str(r.get("type")) not in ("texture", "5") or str(r.get("file", "")).lower().endswith(".matexture"):
            bad.append(f"replace {r.get('type')} {r.get('id')}")
    if bad:
        raise ColourwayError(f"{drm} is a new colourway: it can change textures and materials only, "
                             f"not {', '.join(bad)} (the model is shared with the other colourways)")


def mesh_override(fs, cw: dict, ov: Optional[modbuild.Override] = None,
                  exclude: Iterable[str] = api.MERGED_LABELS) -> modbuild.Override:
    """The colourway's DRM: ``ov`` (the mod's target on it) or a plain copy of its base, with an own root id."""
    e = api.active_entry(fs, cw["base"], exclude_labels=tuple(exclude))
    if ov is None:
        ov = modbuild.Override(cw["mesh"], copy.deepcopy(fs.manifest(e)), [])
    m = ov.manifest
    ident, loc = m.ids[m.main_index], m.locs[m.main_index]
    old = (ident.res_type, ident.res_id)
    rep = next((r for r in ov.replacements if (r.res_type, r.res_id) == old), None)
    if rep is None:
        _i, d = _root(fs, fs.manifest(e), e.name)
        rep = modbuild.Replacement(*old, d.serialize(), 0, "colourway root", ref_size=d.new_ref_size)
        ov.replacements.append(rep)
    rep.res_id = cw["package_id"]
    custom.retag(ident, loc, ident.res_type, cw["package_id"])
    return ov


# ------------------------------------------------------------------------------ the hero table's rules
class HeroRules:
    """Which colourway each hero's components wear (one table for all heroes)."""

    def __init__(self, fs):
        e = api.active_entry(fs, HERO_DRM)
        self.manifest = fs.manifest(e)
        a = next((a for a in fs.assets(self.manifest, e.name) if (a.res_type, a.res_id) == (DTP_TYPE, HERO_DTP)), None)
        if a is None:
            raise ColourwayError(f"{HERO_DRM}: the hero table is missing")
        self.d = d = DTP(a.parts[0].load())
        P, S = d.ptrs, d.u16s
        root = P.get(0)
        heroes = P.get(root + 8) if root is not None else None
        n = d.body[root + 0x10] if heroes is not None else 0
        if not n or heroes + HERO_REC * n > len(d.body):
            raise ColourwayError(f"{HERO_DRM}: hero table layout not recognised")
        self.hero: Dict[int, int] = {}                    # hero object id -> its record
        for h in range(n):
            rec = heroes + HERO_REC * h
            lst = P.get(rec + 0x170)
            for k in range(d.u32(rec + 0x178) if lst is not None else 0):
                obj = S.get(lst + OUTFIT_REF * k + 8)
                if obj is not None:
                    self.hero.setdefault(obj, rec)

    def entries(self, rec: int) -> Dict[int, int]:
        """Component object id -> its entry, for one hero record."""
        P, S = self.d.ptrs, self.d.u16s
        arr = P.get(rec + 0x238)
        return {S.get(arr + ENTRY_REC * k): arr + ENTRY_REC * k
                for k in range(self.d.u32(rec + 0x240) if arr is not None else 0)}

    def pick(self, entry: int, costume: int, variant: int, P: Optional[dict] = None) -> Tuple[int, int]:
        """(component costume, colourway) the game picks (exe 0x1EC4700)."""
        d, P = self.d, P or self.d.ptrs
        res, which = P[entry + 0x10], d.u32(entry + 0x20)
        for k in range(d.body[entry + 0x30]):
            rule = P[entry + 0x28] + RULE_REC * k
            hold = True
            for j in range(d.body[rule + 0x10]):
                typ, neg, c, v = struct.unpack_from("<IBxxxii", d.body, P[rule + 8] + COND_REC * j)
                ok = c == costume if typ == 0 else (c == costume and v == variant) if typ == 1 else False
                hold = hold and (ok != bool(neg) if typ in (0, 1) else False)
            if hold:
                which = d.u32(rule)
                break
        return struct.unpack_from("<ii", d.body, res + 8 * which)

    def add(self, hero_obj: int, component: int, new: List[Tuple[int, Tuple[int, int]]],
            keep: List[Tuple[int, int]]) -> None:
        """Put the rules ``new`` [(owner costume, (component costume, colourway))] in front of the component's.

        A component without an entry gets one.  That ends its default behaviour (follow the owner's colourway),
        so ``keep`` [(owner costume, colourway)] writes it out as rules for the outfits that wear it."""
        d, rec = self.d, self.hero.get(hero_obj)
        if rec is None:
            raise ColourwayError(f"{HERO_DRM}: no record for hero object {hero_obj}")
        have = self.entries(rec)
        if component not in have:
            ent = _grow(d, rec + 0x238, rec + 0x240, (U16_FILL + bytes(6)) * 2 + bytes(ENTRY_REC - 16))
            d.set_u16(ent, component)
            d.set_u16(ent + 8, hero_obj)
            old_res, old_rules, default = [(0, -1)], 0, 0
            rules = [((0, 0, c, 0), r) for c, r in new] + [((1, 0, c, v), (0, v)) for c, v in keep]
        else:
            ent = have[component]
            P = d.ptrs
            arr = P[ent + 0x10]
            old_res = [struct.unpack_from("<ii", d.body, arr + 8 * k) for k in range(d.u32(ent + 0x18))]
            old_rules, default = d.body[ent + 0x30], d.u32(ent + 0x20)
            rules = [((0, 0, c, 0), r) for c, r in new]
        if len(rules) + old_rules > 255:
            raise ColourwayError(f"component object {component}: more than 255 colourway rules")
        results = list(old_res)
        for _c, r in rules:
            if r not in results:
                results.append(r)
        src = d.ptrs.get(ent + 0x28)
        conds = d.append(b"".join(struct.pack("<IBxxxii", *c) for c, _r in rules), 16)
        arr = d.append(b"".join(struct.pack("<IIQQ", results.index(r), 0, 0, 1) for _c, r in rules)
                       + (bytes(d.body[src:src + RULE_REC * old_rules]) if old_rules else b""), 16)
        for k in range(len(rules)):
            d.slots[0].append((arr + RULE_REC * k + 8, conds + COND_REC * k))
        if old_rules:
            d.copy_relocs(src, RULE_REC * old_rules, arr + RULE_REC * len(rules))
        res = d.append(b"".join(struct.pack("<ii", *r) for r in results), 16)
        d.respoint(ent + 0x10, res)
        d.respoint(ent + 0x28, arr)
        d.set_u32(ent + 0x18, len(results))
        d.set_u32(ent + 0x20, default)
        d.body[ent + 0x30] = len(rules) + old_rules

    def override(self) -> modbuild.Override:
        return modbuild.Override(HERO_DRM, copy.deepcopy(self.manifest), [modbuild.Replacement(
            DTP_TYPE, HERO_DTP, self.d.serialize(), 0, "component colourway rules", ref_size=self.d.new_ref_size)])


# ------------------------------------------------------------------------------ merging
def merge(fs, outfits: List[tuple], wearers: Dict[int, Set[int]]) -> Tuple[List[modbuild.Override], List[str]]:
    """The shared files with every outfit's colourways in them.

    ``outfits``: [(spec, hero object id, costume index)] of all new outfits; ``wearers``: component object id ->
    the costume indices of the game's outfits that spawn it."""
    jobs: Dict[str, list] = {}
    roots: Dict[int, Tuple[str, str]] = {}              # root id -> (who uses it, DRM name)
    for sp, _h, _i in outfits:
        roots[sp.package_id] = f"new outfit {sp.mod}/{sp.key}", sp.mesh
    for sp, hero_obj, index in outfits:
        for cw in sp.native_colourways or []:
            who, mesh = f"{sp.mod}/{sp.key} {cw['component']}", cw.get("mesh")
            if mesh and roots.setdefault(cw["package_id"], (who, mesh))[1] != mesh:
                raise ColourwayError(f"{who} and {roots[cw['package_id']][0]} have the same id; give the new component "
                                     f"another key")
            jobs.setdefault(cw["component"], []).append((sp, hero_obj, index, cw))
    if not jobs:
        return [], []
    rules = HeroRules(fs)
    overrides, lines, expect = [], [], []
    for name, rows in jobs.items():
        comp = Component(fs, name)
        hero_obj, obj = rows[0][1], rows[0][3]["object"]
        if any(r[1] != hero_obj for r in rows):
            raise ColourwayError(f"native component '{name}' is dressed for two different heroes")
        rec = rules.hero.get(hero_obj)
        ent = rules.entries(rec).get(obj) if rec is not None else None
        costumes = sorted(wearers.get(obj, ()))
        variants = range(-1, max(comp.vanilla))
        keep = []
        if ent is None:
            if len(comp.meshes) > 1:
                raise ColourwayError(f"native component '{name}' has several costumes and no rules of its own: how the "
                                     f"game dresses it is not known, so it cannot be recoloured safely")
            keep = [(c, v) for c in costumes for v in variants if v >= 0]
            expect += [(hero_obj, obj, c, v, (0, v)) for c in costumes for v in variants]
        else:
            P = rules.d.ptrs
            expect += [(hero_obj, obj, c, v, rules.pick(ent, c, v, P)) for c in range(64) for v in range(-1, 24)
                       if c not in {r[2] for r in rows}]
        new, added = [], {}
        for sp, _h, index, cw in rows:
            mesh = cw.get("mesh") or cw["base"]
            if not cw.get("mesh"):
                costume, slot = comp.index(mesh)          # one of the game's own
            elif mesh in added:
                costume, slot = added[mesh]               # two outfits share a new component
            else:
                costume = comp.find(cw["base"])
                slot = comp.add(costume, cw["package_id"], mesh)
                added[mesh] = costume, slot
            new.append((index, (costume, slot)))
            expect += [(hero_obj, obj, index, v, (costume, slot)) for v in (-1, 0, 5)]
            lines.append(f"  {name}: colourway {slot} for costume #{index} ({sp.mod}/{sp.key}), {mesh}")
        rules.add(hero_obj, obj, new, keep)
        if added:
            overrides.append(comp.override())
    ov = rules.override()
    _check(rules, ov.replacements[0].payload, expect)
    return overrides + [ov], lines


def _check(rules: HeroRules, payload: bytes, expect: list) -> None:
    """Re-read the written hero table: new outfits wear their colourways, all others wear what they did."""
    rules.d = DTP(payload)
    P, entries = rules.d.ptrs, {}
    for hero_obj, obj, costume, variant, want in expect:
        if hero_obj not in entries:
            entries[hero_obj] = rules.entries(rules.hero[hero_obj])
        got = rules.pick(entries[hero_obj][obj], costume, variant, P)
        if got != tuple(want):
            raise ColourwayError(f"self-check of the colourway rules failed: component object {obj}, costume "
                                 f"#{costume} colourway {variant} gives {got}, expected {tuple(want)}")
