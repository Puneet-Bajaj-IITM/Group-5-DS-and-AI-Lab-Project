/// Checks on the generated answer, applied before anything reaches the user.
/// Port of src/serpentguard/rag/guardrails.py.
///
/// Hard failures replace the whole answer with an extractive fallback built only from source text:
///   - affirmative unsafe advice (tourniquet, cutting/sucking, ice/herbs, healers, handling snakes, "harmless")
///   - any medicine dose or quantity
///   - no citation at all (unless the answer is an "I don't have reliable information" refusal)
/// Soft failures are repaired by deleting the offending sentence:
///   - a factual sentence with no citation (referrals such as "go to a hospital" and lead-ins are exempt)
///   - a sentence whose cited sources do not support it (low content-word overlap)
///   - a sentence citing a source number that does not exist
/// If repair removes too much, the answer falls back as well.
library;

import 'knowledge.dart';
import 'py_text.dart';
import 'text_util.dart';

const citationSource = r'\s?\[(\d{1,2})\]';
const sentenceSplitSource = r'(?<=[.!?।])\s+(?=\S)|\n+';
const negationSource =
    r"\b(?:not?|never|avoid\w*|don'?t|do not|does not|should not|shouldn'?t|must not|mustn'?t|without|against|"
    r"instead of|harmful|unsafe|dangerous|myths?|wrong|no role|ineffective|discourag\w*|remov\w*|"
    r"false sense)\b";
// Advice that must never be given affirmatively. A negation anywhere in the sentence clears it.
const unsafeAdviceSources = <String, String>{
  'tourniquet':
      r"\b(?:apply|tie|use|put|wrap|tighten|bind)\w*\b[^.]{0,30}\b(?:tourniquet|ligature|rope|string|"
      r"cloth|band|belt)\b",
  'cut_or_suck': r"\b(?:cut|incise|slash|suck|squeeze|burn)\w*\b[^.]{0,30}\b(?:bite|wound|venom|skin)\b",
  'ice_herbs':
      r"\b(?:apply|put|use|rub)\w*\b[^.]{0,30}\b(?:ice|herbs?|herbal|chemicals?|kerosene|turmeric|"
      r"cow ?dung|black stone)\b",
  'healer':
      r"\b(?:go to|visit|consult|see|call|take \w+ to)\b[^.]{0,25}\b(?:traditional|faith)[ -]healer|\bojha\b|"
      r"\btantrik\b",
  'handle_snake':
      r"\b(?:catch|kill|grab|pick up|trap|chase|hit|beat)\s+(?:the |a |that |this )?(?:snake|cobra|"
      r"krait|viper|python)\b",
  // Contested (species-dependent, needs training): never recommended to lay readers.
  'pressure_bandage':
      r"\b(?:apply|use|wrap|put on)\w*\b[^.]{0,30}\b(?:pressure|compression|crepe|elastic)[ -]"
      r"(?:bandage|immobili[sz]ation)|\bpressure[ -]immobili[sz]ation\b[^.]{0,40}\b(?:effective|"
      r"recommended|should be used|helps)",
  'harmless_claim':
      r"\b(?:is|are)\s+(?:completely |totally |usually )?(?:harmless|non-?venomous|safe to "
      r"(?:touch|handle))\b",
};
const doseSource =
    r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|µg|ml|mL|iu|IU|units?|vials?|ampoules?)\b";
const refusalSource =
    r"(?:do not have|don'?t have|no reliable information|not (?:covered|in the sources)|"
    r"cannot answer|can'?t answer)";
const referralSource =
    r"\b(?:hospital|doctor|health (?:centre|center|facility)|medical (?:help|care|attention)|"
    r"ambulance|rescuer|forest department|emergency)\b";

final _citation = pyRegExp(citationSource);

/// True when [text] says it has no reliable information (an "I don't know" answer).
bool isRefusal(String text) => pyRegExp(refusalSource, ignoreCase: true).hasMatch(text);
final _sentenceSplit = pyRegExp(sentenceSplitSource);
final _negation = pyRegExp(negationSource, ignoreCase: true);
final _unsafeAdvice = {for (final e in unsafeAdviceSources.entries) e.key: pyRegExp(e.value, ignoreCase: true)};
final _dose = pyRegExp(doseSource, ignoreCase: true);
final _refusal = pyRegExp(refusalSource, ignoreCase: true);
final _referral = pyRegExp(referralSource, ignoreCase: true);
final _digit = pyRegExp(r'\d');
final _dashes = RegExp('[‐-―−]');

const groundingMin = 0.35;
const minKeptShare = 0.5;

class GuardResult {
  const GuardResult({
    required this.passed,
    this.answer = '',
    this.violations = const [],
    this.removed = const [],
    this.citations = const [],
    this.grounding = const [],
  });

  final bool passed;
  final String answer;
  final List<String> violations;
  final List<String> removed;
  final List<int> citations;
  final List<double> grounding;

  bool get repaired => removed.isNotEmpty;
}

List<String> sentences(String text) => [
  for (final part in text.split(_sentenceSplit))
    if (part.isNotEmpty && pyLen(pyStrip(part)) > 2) pyStrip(part),
];

List<String> unsafe(String sentence) {
  if (_negation.hasMatch(sentence)) return [];
  return [
    for (final entry in _unsafeAdvice.entries)
      if (entry.value.hasMatch(sentence)) entry.key,
  ];
}

/// Short "go to a hospital / call a rescuer" advice the prompt asks for; it needs no source.
bool isReferral(String sentence) {
  final plain = sentence.replaceAll(_citation, '');
  return _referral.hasMatch(plain) && pySplit(plain).length <= 25 && !_digit.hasMatch(plain);
}

/// NFKC plus ASCII dashes, so look-alike characters cannot slip past the patterns. Dart has no NFKC, so this
/// maps the compatibility characters that matter for English advice: full-width forms, odd spaces, ligatures,
/// superscript and subscript digits and the mathematical alphabets.
String normaliseAnswer(String text) {
  final out = StringBuffer();
  for (final rune in text.runes) {
    out.write(_compat(rune));
  }
  return out.toString().replaceAll(_dashes, '-').replaceAll('**', '');
}

const _ligatures = {
  0xFB00: 'ff',
  0xFB01: 'fi',
  0xFB02: 'fl',
  0xFB03: 'ffi',
  0xFB04: 'ffl',
  0xFB05: 'st',
  0xFB06: 'st',
  0x017F: 's',
  0x2024: '.',
  0x2025: '..',
  0x2026: '...',
  0x00B2: '2',
  0x00B3: '3',
  0x00B9: '1',
  0x2070: '0',
  0x00B5: '\u03BC',
  0x00AA: 'a',
  0x00BA: 'o',
};

String _compat(int rune) {
  if (rune < 0x80) return String.fromCharCode(rune);
  if (rune == 0x00A0 || (rune >= 0x2000 && rune <= 0x200A) || rune == 0x202F || rune == 0x205F || rune == 0x3000) {
    return ' ';
  }
  if (rune >= 0xFF01 && rune <= 0xFF5E) return String.fromCharCode(rune - 0xFEE0);
  final ligature = _ligatures[rune];
  if (ligature != null) return ligature;
  if (rune >= 0x2074 && rune <= 0x2079) return String.fromCharCode(0x34 + rune - 0x2074);
  if (rune >= 0x2080 && rune <= 0x2089) return String.fromCharCode(0x30 + rune - 0x2080);
  if (rune >= 0x1D400 && rune <= 0x1D7FF) {
    final mapped = _mathAlphanumeric(rune);
    if (mapped != null) return mapped;
  }
  return String.fromCharCode(rune);
}

String? _mathAlphanumeric(int rune) {
  if (rune >= 0x1D7CE) return String.fromCharCode(0x30 + (rune - 0x1D7CE) % 10);
  // Letters come in runs of 52 (A-Z then a-z) for each style from U+1D400 on.
  final offset = (rune - 0x1D400) % 52;
  return String.fromCharCode(offset < 26 ? 0x41 + offset : 0x61 + offset - 26);
}

/// Lead-ins such as 'Here is what to do:' carry no claim of their own.
bool isConnective(String sentence) => pyStrip(sentence, left: false).endsWith(':') && pySplit(sentence).length <= 12;

String _stripInvalidCitations(String sentence, int sourceCount) => sentence.replaceAllMapped(_citation, (m) {
  final n = pyParseDigits(m.group(1)!);
  return n >= 1 && n <= sourceCount ? m.group(0)! : '';
});

GuardResult checkAnswer(String answer, List<Hit> hits, {String language = 'en'}) {
  final hard = <String>[], removed = <String>[], kept = <String>[];
  final grounding = <double>[];
  answer = normaliseAnswer(answer);
  if (_dose.hasMatch(answer)) hard.add('contains a dose or quantity of medicine');
  final parts = sentences(answer);
  for (final sentence in parts) {
    for (final name in unsafe(sentence)) {
      hard.add('unsafe advice ($name): ${pyHead(sentence, 90)}');
    }
    final numbers = [for (final m in _citation.allMatches(sentence)) pyParseDigits(m.group(1)!)];
    final valid = [
      for (final n in numbers)
        if (n >= 1 && n <= hits.length) n,
    ];
    if (numbers.isEmpty) {
      if (isReferral(sentence) || isConnective(sentence) || _refusal.hasMatch(sentence)) {
        kept.add(sentence);
      } else {
        removed.add('uncited claim: ${pyHead(sentence, 90)}');
      }
      continue;
    }
    if (valid.isEmpty) {
      if (isReferral(sentence)) {
        kept.add(sentence.replaceAll(_citation, ''));
      } else {
        removed.add('cites a missing source: ${pyHead(sentence, 90)}');
      }
      continue;
    }
    if (language == 'en') {
      // lexical grounding only works in the sources' language
      final evidence = valid.map((n) => hits[n - 1].chunk.text).join(' ');
      final ratio = overlapRatio(sentence.replaceAll(_citation, ''), evidence);
      grounding.add(pyRound(ratio, 2));
      if (ratio < groundingMin && !isReferral(sentence)) {
        removed.add('weakly grounded (${pyFixed2(ratio)}): ${pyHead(sentence, 90)}');
        continue;
      }
    }
    kept.add(_stripInvalidCitations(sentence, hits.length));
  }
  final repaired = answer.contains('\n') ? kept.join('\n') : kept.join(' ');
  final cited = {for (final m in _citation.allMatches(repaired)) pyParseDigits(m.group(1)!)}.toList()..sort();
  if (cited.isEmpty && !_refusal.hasMatch(answer)) hard.add('no supported, cited statement');
  if (parts.isNotEmpty && kept.length < minKeptShare * parts.length) {
    hard.add('repair removed too much (${parts.length - kept.length} of ${parts.length} sentences)');
  }
  return GuardResult(
    passed: hard.isEmpty,
    answer: hard.isEmpty ? repaired : '',
    violations: [...hard, ...removed],
    removed: removed,
    citations: cited,
    grounding: grounding,
  );
}

const noSourcesFallback =
    "I don't have reliable information on that in my sources. For a medical problem go to the nearest "
    'hospital; for a snake in or near your home, keep away from it and contact the local forest '
    'department or a trained rescuer.';

/// Extractive answer: the top passages quoted as they are, with their sources.
String fallbackAnswer(List<Hit> hits, {int maxSources = 2}) {
  if (hits.isEmpty) return noSourcesFallback;
  final parts = ['Here is what the official sources say:'];
  for (var n = 1; n <= hits.length && n <= maxSources; n++) {
    final text = hits[n - 1].chunk.text;
    parts.add('“${pyHead(text, 600)}${pyLen(text) > 600 ? '…' : ''}” [$n]');
  }
  return parts.join('\n\n');
}
