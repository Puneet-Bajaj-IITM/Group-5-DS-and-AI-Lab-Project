"""Link free text to the app's 184 species ids (0-183) by exact name, never by guessing.

Matches are recorded with the alias that fired, so every link can be audited. An alias that could mean more
than one species (for example "cobra") is a *group* match: it is kept as evidence but never becomes a species id.
"""

import csv
import json
import re
from collections import defaultdict

from . import RAG_DIR, ROOT

SPECIES_JSON = ROOT / "app" / "assets" / "species.json"
ALIASES_CSV = RAG_DIR / "species_aliases.csv"
GROUP_GENERA = {
    "krait": ["Bungarus"],
    "cobra": ["Naja"],
    "python": ["Python", "Malayopython"],
    "sea snake": ["Hydrophis", "Laticauda", "Enhydrina", "Aipysurus"],
    "pit viper": ["Craspedocephalus", "Trimeresurus", "Hypnale", "Protobothrops", "Ovophis"],
}


def fold(text):
    """Lower-case, drop apostrophes, turn other punctuation into single spaces."""
    text = text.lower().replace("'", "").replace("’", "")
    return " ".join(re.sub(r"[^\w\s]+", " ", text).split())


def _variants(common):
    """'Spectacled (Indian) cobra' -> 'spectacled indian cobra', 'spectacled cobra', 'indian cobra'."""
    names = {common}
    match = re.match(r"^(.*?)\s*\(([^)]+)\)\s*(.*)$", common)
    if match:
        before, inner, after = match.groups()
        names.update({f"{before} {after}".strip(), f"{inner} {after}".strip()})
    return names


class SpeciesLinker:
    def __init__(self, species_path=SPECIES_JSON, aliases_path=ALIASES_CSV):
        self.species_path = species_path
        self.species = {row["id"]: row for row in json.load(open(species_path, encoding="utf-8"))}
        self.by_name = {row["species"]: row["id"] for row in self.species.values()}
        raw = defaultdict(set)
        self.group_aliases = {}
        for row in self.species.values():
            sid, binomial = row["id"], row["species"]
            genus, epithet = binomial.split(" ", 1)
            raw[fold(binomial)].add(sid)
            raw[fold(f"{genus[0]}. {epithet}")].add(sid)
            for name in _variants(row["common"] or ""):
                if name:
                    raw[fold(name)].add(sid)
            for regional in row.get("regional", []):
                for key in (regional["name"], regional["latin"]):
                    if key:
                        raw[fold(key)].add(sid)
        try:
            with open(aliases_path, encoding="utf-8", newline="") as file:
                for row in csv.DictReader(file):
                    ids = {self.by_name[name.strip()] for name in row["species"].split(";") if name.strip() in self.by_name}
                    if row["kind"] == "group":
                        self.group_aliases[fold(row["alias"])] = ids
                    else:
                        raw[fold(row["alias"])].update(ids)
        except FileNotFoundError:
            pass
        for word, genera in GROUP_GENERA.items():
            self.group_aliases.setdefault(word, {s["id"] for s in self.species.values()
                                                 if s["species"].split(" ")[0] in genera})
        self.exact = {alias: next(iter(ids)) for alias, ids in raw.items() if alias and len(ids) == 1}
        self.ambiguous = {alias: ids for alias, ids in raw.items() if alias and len(ids) > 1}
        for alias, ids in self.ambiguous.items():
            self.group_aliases.setdefault(alias, ids)
        latin = sorted((a for a in self.exact if a.isascii() and len(a) >= 4), key=len, reverse=True)
        group = sorted((a for a in self.group_aliases if a.isascii() and len(a) >= 4), key=len, reverse=True)
        self._latin = re.compile(r"(?<![a-z0-9])(" + "|".join(map(re.escape, latin)) + r")(?![a-z0-9])") if latin else None
        self._group = re.compile(r"(?<![a-z0-9])(" + "|".join(map(re.escape, group)) + r")(?![a-z0-9])") if group else None
        self._native = sorted((a for a in self.exact if not a.isascii()), key=len, reverse=True)

    def link(self, text):
        """Return (species_ids, evidence). Evidence items: {alias, species_id | species_ids, kind}."""
        folded = fold(text)
        ids, evidence = set(), []
        if self._latin:
            for match in self._latin.finditer(folded):
                alias = match.group(1)
                ids.add(self.exact[alias])
                evidence.append({"alias": alias, "species_id": self.exact[alias], "kind": "exact"})
        for alias in self._native:
            if alias in folded:
                ids.add(self.exact[alias])
                evidence.append({"alias": alias, "species_id": self.exact[alias], "kind": "exact_native"})
        if self._group:
            for match in self._group.finditer(folded):
                alias = match.group(1)
                if alias not in self.exact:
                    evidence.append({"alias": alias, "species_ids": sorted(self.group_aliases[alias]), "kind": "group"})
        seen, unique = set(), []
        for item in evidence:
            key = (item["alias"], item["kind"])
            if key not in seen:
                seen.add(key)
                unique.append(item)
        return sorted(ids), unique

    def tag_chunk(self, chunk):
        chunk.species_ids, chunk.species_match = self.link(chunk.text)
        if not chunk.species_ids and chunk.section_path:
            # A chunk inside a species profile inherits the species named by its section heading.
            ids, evidence = self.link(chunk.section_path[-1])
            if len(ids) == 1:
                chunk.species_ids = ids
                chunk.species_match = [{**e, "kind": "section_heading"} for e in evidence if e["kind"] != "group"]
        return chunk

    def name(self, species_id):
        return self.species[species_id]["species"]
