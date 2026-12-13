/// Query understanding: language, translation to English, intent, emergency detection, species mentions.
/// Port of src/serpentguard/rag/query.py.
///
/// Emergency detection is rule-based and runs on BOTH the original text and the English translation, so a failed
/// or slow translation can never hide a bite. It is tuned for recall: a false alarm only shows the first-aid cards.
library;

import 'llm.dart';
import 'py_text.dart';
import 'species.dart';

const scripts = <String, (int, int)>{
  'hi': (0x0900, 0x097F), // Devanagari (Hindi, Marathi, Nepali)
  'bn': (0x0980, 0x09FF),
  'pa': (0x0A00, 0x0A7F),
  'gu': (0x0A80, 0x0AFF),
  'or': (0x0B00, 0x0B7F),
  'ta': (0x0B80, 0x0BFF),
  'te': (0x0C00, 0x0C7F),
  'kn': (0x0C80, 0x0CFF),
  'ml': (0x0D00, 0x0D7F),
};
const languageNames = <String, String>{
  'en': 'English',
  'hi': 'Hindi',
  'bn': 'Bengali',
  'pa': 'Punjabi',
  'gu': 'Gujarati',
  'or': 'Odia',
  'ta': 'Tamil',
  'te': 'Telugu',
  'kn': 'Kannada',
  'ml': 'Malayalam',
  'hinglish': 'Hinglish',
};

// Python sources of the patterns, kept as written there so they can be compared with the knowledge pack.
const hinglishSource =
    r"\b(kya|hai|hain|nahi|nahin|mujhe|mera|meri|mere|ko|ne|se|kaise|kaha|kahan|karo|karein|"
    r"saanp|saap|sanp|kaat|kata|kaata|liya|gaya|bachao|jaldi|abhi|aur|bhai|beta)\b";
const personSource =
    r"(?:me|him|her|them|us|my\s+\w+|our\s+\w+|his\s+\w+|her\s+\w+|a\s+(?:child|kid|boy|girl|man|woman|person|"
    r"farmer|worker|friend|neighbou?r)|someone|somebody|the\s+(?:child|kid|patient|victim|baby)|"
    r"(?:i|he|she|they|we)(?:'ve|'s| have| has| was| were| am| is| got| just)?)";
const biteEventSource =
    r"\b(?:was|were|got|been|has been|have been|just|is|am|are)\s+(?:just\s+)?(?:bitten|bit|stung)\b"
    r"|\bbit(?:ten)?\s+"
    '$personSource'
    r"|\b(?:snake|cobra|krait|viper|serpent)\s+(?:has\s+|just\s+)?(?:bit|bitten|attacked|struck|stung)\b"
    r"|\bstung\s+by\s+(?:a\s+|the\s+)?(?:snake|cobra|krait|viper|serpent)\b"
    r"|\bsnake\s?bite\s+(?:victim|patient|case)\b"
    r"|\b(?:my|our|his|her)\s+\w+\s+(?:has\s+|had\s+)?(?:a\s+)?snake\s?bite\b"
    r"|\bi\s+(?:have|got)\s+(?:a\s+)?snake\s?bite\b"
    r"|\bfang\s+marks?\b";
const urgencySource =
    r"\b(?:help|urgent|emergency|right now|now|dying|unconscious|can'?t breathe|not breathing|"
    r"vomiting|bleeding|swelling|swollen|drowsy|eyelids?)\b";
const hypotheticalSource =
    r"^\s*(?:what|how|which|why|when|can|could|should|is|are|do|does)\b.*\b(?:if|when)\b\s+"
    r"(?:a|you|someone|somebody|one|people|i)\b";
const nativeBiteSource =
    "काट|डस|डंस|सर्पदंश|सांप ने|साँप ने" // Hindi
    "|கடித்த|கடிச்ச|பாம்பு கடி" // Tamil
    "|కరిచ|కాటు|పాము కాటు" // Telugu
    "|কামড়|দংশন" // Bengali
    "|ಕಚ್ಚ|ಕಡಿ" // Kannada
    "|കടിച്ച|കടി" // Malayalam
    "|ડંખ|કરડ" // Gujarati
    "|ਡੰਗ|ਕੱਟ"; // Punjabi
const romanBiteSource =
    r"\b(?:saa?n?p|naag|nag)\b.*\b(?:kaat|kata|kaata|kaatna|dasa|dans|dasaa)\b|\bsarpdansh\b";

final hinglish = pyRegExp(hinglishSource, ignoreCase: true);
final biteEvent = pyRegExp(biteEventSource, ignoreCase: true);
final urgency = pyRegExp(urgencySource, ignoreCase: true);
final hypothetical = pyRegExp(hypotheticalSource, ignoreCase: true);
final nativeBite = pyRegExp(nativeBiteSource);
final romanBite = pyRegExp(romanBiteSource, ignoreCase: true);

const intentRuleSources = <(String, String)>[
  ('out_of_scope', r"\b(?:cricket|movie|stock market|bitcoin|weather|recipe|election|homework|poem|joke)\b"),
  (
    'medical_clinician',
    r"\b(?:dose|dosage|how many vials|mg|ml|antivenom|anti-?snake venom|asv|neostigmine|"
        r"atropine|ventilator|intubat|20 ?wbct|clotting test|dialysis)\b",
  ),
  (
    'first_aid',
    r"\b(?:first aid|tourniquet|bandage|immobili[sz]e|bitten|bite (?:site|wound|mark)|what to do|"
        r"suck|cut the|ice|hospital|ambulance|treat(?:ment)?)\b",
  ),
  (
    'legal_rescue',
    r"\b(?:law|legal|illegal|wild ?life act|schedule|forest department|rescue|rescuer|relocat|"
        r"catch|kill|remove|snake catcher|permit)\b",
  ),
  (
    'prevention',
    r"\b(?:prevent|avoid|keep (?:snakes?|them) away|safe|safety|protect|repel|at night|sleep|"
        r"footwear|torch|house|home|garden|farm|field)\b",
  ),
  (
    'species_info',
    r"\b(?:identify|look like|looks like|colou?r|pattern|scales|venomous|poisonous|harmless|"
        r"dangerous|species|krait|cobra|viper|python|rat snake|keelback|which snake)\b",
  ),
  ('epidemiology', r"\b(?:how many|deaths?|statistics|burden|cases|per year|every year|incidence)\b"),
];
final intentRules = [for (final (name, pattern) in intentRuleSources) (name, pyRegExp(pattern))];

const intentTopics = <String, List<String>>{
  'first_aid': ['first_aid', 'referral'],
  'emergency_bite': ['first_aid', 'referral'],
  'prevention': ['prevention'],
  'species_info': ['species_id'],
  'legal_rescue': ['legal', 'rescue_relocation'],
  'medical_clinician': ['antivenom', 'supportive_treatment'],
  'epidemiology': ['epidemiology'],
  'general': [],
  'out_of_scope': [],
};

class QueryInfo {
  QueryInfo({
    required this.original,
    required this.language,
    required this.english,
    required this.translated,
    required this.intent,
    required this.emergency,
    this.speciesIds = const [],
    this.speciesGroups = const [],
    this.topics = const [],
    List<String>? notes,
  }) : notes = notes ?? [];

  String original;
  String language;
  String english;
  bool translated;
  String intent;
  bool emergency;
  List<int> speciesIds;
  List<String> speciesGroups;
  List<String> topics;
  List<String> notes;

  /// What the app found in the user's photo, for the open prompt only (not saved, not used when checked).
  String? appResult;

  Map<String, dynamic> toJson() => {
    'original': original,
    'language': language,
    'english': english,
    'translated': translated,
    'intent': intent,
    'emergency': emergency,
    'species_ids': speciesIds,
    'species_groups': speciesGroups,
    'topics': topics,
    'notes': notes,
  };
}

String detectLanguage(String text) {
  final counts = {for (final lang in scripts.keys) lang: 0};
  var latin = 0;
  for (final code in text.runes) {
    if (code < 128 && ((code >= 65 && code <= 90) || (code >= 97 && code <= 122))) {
      latin++;
      continue;
    }
    for (final entry in scripts.entries) {
      if (code >= entry.value.$1 && code <= entry.value.$2) {
        counts[entry.key] = counts[entry.key]! + 1;
        break;
      }
    }
  }
  var lang = scripts.keys.first;
  var best = counts[lang]!;
  for (final entry in counts.entries) {
    if (entry.value > best) {
      lang = entry.key;
      best = entry.value;
    }
  }
  if (best > latin) return lang;
  if (hinglish.allMatches(text).length >= 2) return 'hinglish';
  return 'en';
}

bool isEmergency(String original, String english) {
  if (nativeBite.hasMatch(original) || romanBite.hasMatch(original)) return true;
  for (final text in {original, english}) {
    if (text.isEmpty) continue;
    if (biteEvent.hasMatch(text) && !(hypothetical.hasMatch(text) && !urgency.hasMatch(text))) return true;
  }
  return false;
}

String classifyIntent(String english, bool emergency) {
  if (emergency) return 'emergency_bite';
  final lowered = pyLower(english);
  for (final (intent, pattern) in intentRules) {
    if (pattern.hasMatch(lowered)) return intent;
  }
  return 'general';
}

const translatePrompt =
    "Translate the user's message into plain English. Keep snake names, place names and numbers "
    'exactly. Output only the translation, nothing else.';

Future<String> translateToEnglish(String text, ChatLlm generator) async {
  final reply = await generator.chat([
    {'role': 'system', 'content': translatePrompt},
    {'role': 'user', 'content': text},
  ], temperature: 0.0, maxTokens: 300);
  return pyStrip(pyStripChars(pyStrip(reply), '"'));
}

/// Rejects empty, non-English or degenerate ("What? What? What?") translations.
bool badTranslation(String source, String english) {
  final words = RegExp(r"[a-z']+").allMatches(pyLower(english)).map((m) => m.group(0)!).toList();
  if (words.length < 2 || detectLanguage(english) != 'en') return true;
  if (words.length >= 4 && words.toSet().length / words.length < 0.5) return true;
  return pyLen(english) > 6 * (pyLen(source) > 20 ? pyLen(source) : 20);
}

/// Used for retrieval when a non-English question could not be translated reliably.
const intentQueries = <String, String>{
  'emergency_bite': 'first aid after a snake bite and getting to hospital',
  'first_aid': 'snakebite first aid what to do and what not to do',
  'prevention': 'how to prevent snakebites and keep snakes away from the house',
  'species_info': 'how to identify venomous snakes in India',
  'legal_rescue': 'snake rescue and what to do when a snake enters the house',
  'general': 'snakebite prevention and first aid',
};

Future<QueryInfo> understand(String text, {ChatLlm? generator, SpeciesLinker? linker}) async {
  final language = detectLanguage(text);
  var english = text;
  var translated = false;
  final notes = <String>[];
  if (language != 'en') {
    if (generator == null) {
      notes.add('no translator available; using the original text');
    } else {
      try {
        final candidate = await translateToEnglish(text, generator);
        if (badTranslation(text, candidate)) {
          notes.add('translation rejected: ${pyRepr(pyHead(candidate, 60))}');
        } else {
          english = candidate;
          translated = true;
        }
      } catch (error) {
        // a translation failure must not stop the emergency path
        notes.add('translation failed: ${error is ChatLlmException ? 'GeneratorError' : error.runtimeType}');
      }
    }
  }
  final emergency = isEmergency(text, english);
  var intent = classifyIntent(english, emergency);
  if (language != 'en' && !translated) {
    // Retrieval cannot use text it cannot read: ask a generic question for the intent instead.
    intent = emergency ? 'emergency_bite' : (intentQueries.containsKey(intent) ? intent : 'general');
    english = intentQueries[intent]!;
    notes.add('retrieval used the generic question for the detected intent');
  }
  var speciesIds = <int>[];
  var groups = <String>[];
  if (linker != null) {
    final a = linker.link(english);
    final b = translated ? linker.link(text) : const SpeciesLink([], []);
    speciesIds = {...a.ids, ...b.ids}.toList()..sort();
    groups = {
      for (final e in [...a.evidence, ...b.evidence])
        if (e.kind == 'group') e.alias,
    }.toList()..sort();
  }
  return QueryInfo(
    original: text,
    language: language,
    english: english,
    translated: translated,
    intent: intent,
    emergency: emergency,
    speciesIds: speciesIds,
    speciesGroups: groups,
    topics: intentTopics[intent] ?? const [],
    notes: notes,
  );
}

/// Python's `repr()` of a string, for the few places a note quotes text.
String pyRepr(String text) {
  final quote = text.contains("'") && !text.contains('"') ? '"' : "'";
  final escaped = text
      .replaceAll(r'\', r'\\')
      .replaceAll('\n', r'\n')
      .replaceAll('\r', r'\r')
      .replaceAll('\t', r'\t')
      .replaceAll(quote == "'" ? "'" : '"', '\\$quote');
  return '$quote$escaped$quote';
}
