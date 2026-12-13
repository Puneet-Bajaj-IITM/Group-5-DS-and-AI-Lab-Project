/// Link free text to the app's 184 species ids (0-183) by exact name, never by guessing.
/// Port of src/serpentguard/rag/species.py.
///
/// Matches are recorded with the alias that fired, so every link can be audited. An alias that could mean more
/// than one species (for example "cobra") is a *group* match: it is kept as evidence but never becomes a species id.
library;

import 'knowledge.dart';
import 'py_text.dart';

const groupGenera = <String, List<String>>{
  'krait': ['Bungarus'],
  'cobra': ['Naja'],
  'python': ['Python', 'Malayopython'],
  'sea snake': ['Hydrophis', 'Laticauda', 'Enhydrina', 'Aipysurus'],
  'pit viper': ['Craspedocephalus', 'Trimeresurus', 'Hypnale', 'Protobothrops', 'Ovophis'],
};

final _nonWord = pyRegExp(r'[^\w\s]+');

/// Lower-case, drop apostrophes, turn other punctuation into single spaces.
String fold(String text) {
  text = pyLower(text).replaceAll("'", '').replaceAll('’', '');
  return pySplit(text.replaceAll(_nonWord, ' ')).join(' ');
}

final _variantPattern = pyRegExp(r'^(.*?)\s*\(([^)]+)\)\s*(.*)$');

/// 'Spectacled (Indian) cobra' -> 'spectacled indian cobra', 'spectacled cobra', 'indian cobra'.
Set<String> _variants(String common) {
  final names = {common};
  final match = _variantPattern.firstMatch(common);
  if (match != null) {
    final before = match.group(1)!, inner = match.group(2)!, after = match.group(3)!;
    names.addAll({pyStrip('$before $after'), pyStrip('$inner $after')});
  }
  return names;
}

bool _isAscii(String text) => text.codeUnits.every((unit) => unit < 128);

/// One alias that fired: [speciesId] for an exact name, [speciesIds] for a group.
class AliasEvidence {
  const AliasEvidence(this.alias, this.kind, {this.speciesId, this.speciesIds});
  final String alias, kind;
  final int? speciesId;
  final List<int>? speciesIds;
}

class SpeciesLink {
  const SpeciesLink(this.ids, this.evidence);
  final List<int> ids;
  final List<AliasEvidence> evidence;
}

class SpeciesLinker {
  /// [speciesRows] is assets/species.json; [aliasRows] comes from the knowledge pack.
  SpeciesLinker(List<Map<String, dynamic>> speciesRows, List<AliasRow> aliasRows) {
    for (final row in speciesRows) {
      species[row['id'] as int] = row;
    }
    final byName = {for (final row in species.values) row['species'] as String: row['id'] as int};
    final raw = <String, Set<int>>{};
    void add(String key, int id) => raw.putIfAbsent(fold(key), () => <int>{}).add(id);
    for (final row in species.values) {
      final id = row['id'] as int;
      final binomial = row['species'] as String;
      final space = binomial.indexOf(' ');
      final genus = binomial.substring(0, space), epithet = binomial.substring(space + 1);
      add(binomial, id);
      add('${String.fromCharCode(genus.runes.first)}. $epithet', id);
      for (final name in _variants((row['common'] as String?) ?? '')) {
        if (name.isNotEmpty) add(name, id);
      }
      for (final regional in (row['regional'] as List? ?? const [])) {
        for (final key in [regional['name'] as String?, regional['latin'] as String?]) {
          if (key != null && key.isNotEmpty) add(key, id);
        }
      }
    }
    for (final row in aliasRows) {
      final ids = {
        for (final name in row.species.split(';'))
          if (byName.containsKey(pyStrip(name))) byName[pyStrip(name)]!,
      };
      if (row.kind == 'group') {
        groupAliases[fold(row.alias)] = ids;
      } else {
        raw.putIfAbsent(fold(row.alias), () => <int>{}).addAll(ids);
      }
    }
    groupGenera.forEach((word, genera) {
      groupAliases.putIfAbsent(word, () => {
        for (final row in species.values)
          if (genera.contains((row['species'] as String).split(' ').first)) row['id'] as int,
      });
    });
    raw.forEach((alias, ids) {
      if (alias.isEmpty) return;
      if (ids.length == 1) {
        exact[alias] = ids.first;
      } else if (ids.length > 1) {
        ambiguous[alias] = ids;
      }
    });
    ambiguous.forEach((alias, ids) => groupAliases.putIfAbsent(alias, () => ids));
    int byLength(String a, String b) => b.runes.length.compareTo(a.runes.length);
    final latin = exact.keys.where((a) => _isAscii(a) && a.length >= 4).toList()..sort(byLength);
    final group = groupAliases.keys.where((a) => _isAscii(a) && a.length >= 4).toList()..sort(byLength);
    _latin = latin.isEmpty ? null : _aliasPattern(latin);
    _group = group.isEmpty ? null : _aliasPattern(group);
    _native = exact.keys.where((a) => !_isAscii(a)).toList()..sort(byLength);
  }

  static RegExp _aliasPattern(List<String> aliases) =>
      RegExp('(?<![a-z0-9])(${aliases.map(RegExp.escape).join('|')})(?![a-z0-9])');

  final Map<int, Map<String, dynamic>> species = {};
  final Map<String, Set<int>> groupAliases = {};
  final Map<String, int> exact = {};
  final Map<String, Set<int>> ambiguous = {};
  RegExp? _latin, _group;
  late final List<String> _native;

  /// Returns the linked species ids (sorted) and the evidence for each link.
  SpeciesLink link(String text) {
    final folded = fold(text);
    final ids = <int>{};
    final evidence = <AliasEvidence>[];
    if (_latin != null) {
      for (final match in _latin!.allMatches(folded)) {
        final alias = match.group(1)!;
        ids.add(exact[alias]!);
        evidence.add(AliasEvidence(alias, 'exact', speciesId: exact[alias]));
      }
    }
    for (final alias in _native) {
      if (folded.contains(alias)) {
        ids.add(exact[alias]!);
        evidence.add(AliasEvidence(alias, 'exact_native', speciesId: exact[alias]));
      }
    }
    if (_group != null) {
      for (final match in _group!.allMatches(folded)) {
        final alias = match.group(1)!;
        if (!exact.containsKey(alias)) {
          evidence.add(AliasEvidence(alias, 'group', speciesIds: groupAliases[alias]!.toList()..sort()));
        }
      }
    }
    final seen = <String>{};
    final unique = <AliasEvidence>[];
    for (final item in evidence) {
      if (seen.add('${item.alias}\u0000${item.kind}')) unique.add(item);
    }
    return SpeciesLink(ids.toList()..sort(), unique);
  }

  String name(int speciesId) => species[speciesId]!['species'] as String;
}
