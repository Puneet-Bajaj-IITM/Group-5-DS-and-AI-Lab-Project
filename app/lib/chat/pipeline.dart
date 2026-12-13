/// The chat pipeline. Port of src/serpentguard/rag/chat.py.
///
///     question
///       -> understand (language, translation, intent, emergency, species)
///       -> emergency?  pinned first-aid cards go first, verbatim from official sources (no LLM involved)
///       -> retrieve    BM25, filtered to lay-reader audiences and current documents
///       -> generate    grounded, cited answer in the user's language
///       -> guardrails  citations, unsafe advice, doses, grounding; on failure an extractive fallback replaces it
library;

import 'chat_mode.dart';
import 'generate.dart';
import 'guardrails.dart';
import 'knowledge.dart';
import 'llm.dart';
import 'py_text.dart';
import 'query.dart';
import 'species.dart';

/// "hi", "thanks" and the like: answered without the model when the safety check is off.
final _smallTalk = pyRegExp(
  r"^\s*(?:(hi+|hello|hey|hlo|namaste|namaskar|good\s+(?:morning|afternoon|evening))|"
  r"(thanks?|thank\s+you|thx|ok(?:ay)?|bye|great|nice))(?:\s+(?:there|serpentguard|so\s+much|a\s+lot))?[\s!.,]*$",
  ignoreCase: true,
);

const greetingReply =
    'Ask me about snakes and snakebite safety in India: first aid, what to do when you see a snake, keeping snakes '
    'away from home, or the snake you just photographed.';
const thanksReply =
    'Glad to help. If anyone is ever bitten, use the SOS button and go to the nearest hospital quickly.';

/// The reply to small talk, or null when [text] is a real question.
String? smallTalkReply(String text) {
  final m = _smallTalk.firstMatch(text);
  if (m == null) return null;
  return m.group(1) != null ? greetingReply : thanksReply;
}

/// Tidies the model's source marks for the chat's source chips: "[1, 2]" becomes "[1][2]", and a mark for a source
/// that was not sent (above [sent]) or for the "[APP RESULT]" is dropped.
String normaliseCitations(String text, {int? sent}) {
  var out = text.replaceAll(RegExp(r'\s?\[APP RESULT\]', caseSensitive: false), '');
  out = out.replaceAllMapped(
    RegExp(r'\[(\d{1,2}(?:\s*,\s*\d{1,2})+)\]'),
    (m) => m.group(1)!.split(',').map((n) => '[${n.trim()}]').join(),
  );
  if (sent != null) {
    out = out.replaceAllMapped(RegExp(r'\s?\[(\d{1,2})\]'), (m) => int.parse(m.group(1)!) > sent ? '' : m.group(0)!);
  }
  return out;
}

const outOfScopeReply =
    'I can only help with snakes and snakebite safety in India: first aid, prevention, '
    'identification and what to do when you see a snake.';

class ChatResponse {
  ChatResponse({
    required this.route,
    required this.query,
    this.cards = const [],
    this.answer = '',
    this.citations = const [],
    this.retrieved = const [],
    Map<String, dynamic>? guardrail,
    this.fallbackUsed = false,
    this.timingsMs = const {},
    this.passagesSent = 0,
  }) : guardrail = guardrail ?? {};

  String route;
  QueryInfo query;
  List<Map<String, dynamic>> cards;
  String answer;
  List<Map<String, dynamic>> citations;
  List<Map<String, dynamic>> retrieved;
  Map<String, dynamic> guardrail;
  bool fallbackUsed;
  Map<String, int> timingsMs;

  /// How many passages went into the prompt (not saved; for the timing log).
  int passagesSent;

  Map<String, dynamic> toJson() => {
    'route': route,
    'query': query.toJson(),
    'cards': cards,
    'answer': answer,
    'citations': citations,
    'retrieved': retrieved,
    'guardrail': guardrail,
    'fallback_used': fallbackUsed,
    'timings_ms': timingsMs,
  };
}

/// What the pipeline reports while it works, for a status line.
enum ChatStage { understanding, searching, writing }

typedef ChatStageCallback = void Function(ChatStage stage);

final _referring = pyRegExp(
  r"\b(it|its|they|their|them|this snake|that snake|this species|that species|"
  r"identification|my result|what about|and where|and how)\b",
  ignoreCase: true,
);

final _pointing = pyRegExp(
  r"\b(?:this|that)\s+(?:snake|one|species)\b|\b(?:is|was)\s+(?:this|that|it)\b|\bwhat(?:'s|\s+is)\s+(?:this|that|it)\b|"
  r"\b(?:my|the)\s+(?:photo|picture|result|capture)\b|\bidentification\b",
  ignoreCase: true,
);

final _citationMark = pyRegExp(citationSource);

class ChatPipeline {
  ChatPipeline(this.pack, this.linker, this.llm, {List<Map<String, dynamic>>? cards, this.k = 5, this.openK = 8, this.filters = const Filters()})
    : cards = cards ?? pack.cards;

  final KnowledgePack pack;
  final SpeciesLinker linker;
  ChatLlm llm;
  final List<Map<String, dynamic>> cards;
  final int k;

  /// Passages retrieved when the safety check is off (the open prompt has room for more).
  final int openK;
  final Filters filters;

  /// With a [mode] other than Ask, its topics are boosted too (after the question's own) and, for first aid,
  /// passages that are only about drugs or hospital treatment are left out.
  List<Hit> retrieve(QueryInfo info, {int? limit, ChatMode mode = ChatMode.ask}) {
    var query = info.english;
    if (info.speciesIds.isNotEmpty) {
      // make the species explicit for the retriever too
      query += ' ${info.speciesIds.map(linker.name).join(' ')}';
    }
    if (info.appResult != null) {
      // "what is this?" has no searchable words of its own: search the photo's snake family too.
      final families = {for (final id in info.speciesIds) '${linker.species[id]?['family'] ?? ''}'};
      query += ' snake venomous ${families.join(' ')}';
    }
    final topics = [
      ...info.topics,
      for (final topic in mode.topics)
        if (!info.topics.contains(topic)) topic,
    ];
    final excluded = mode.excludedOnlyTopics;
    return pack.search(
      query,
      k: limit ?? k,
      filters: excluded.isEmpty ? filters : filters.excludingOnlyTopics(excluded),
      speciesIds: info.speciesIds,
      topics: topics,
    );
  }

  /// [identification] is the last captured snake as {species_id, confidence, is_demo} (or null).
  /// With [fastEmergency] a bite never waits for generation: the cards are the answer, as in the phone API.
  ///
  /// With [check] (the default) the whole answer is generated, then checked against the sources and repaired or
  /// replaced. Without it the answer is streamed: [onPartial] gets the text so far each time it grows, and the
  /// text is kept as the model wrote it (see [_streamUnchecked]).
  ///
  /// The [mode] steers retrieval and, without the check, adds one line to the prompt (see [ChatMode]). A bite
  /// question is answered as first aid whatever the mode (Ask already is, so it stays as it was).
  Future<ChatResponse> answer(
    String question, {
    List<Map<String, dynamic>> history = const [],
    Map<String, dynamic>? identification,
    bool fastEmergency = false,
    ChatStageCallback? onStage,
    bool check = true,
    void Function(String partial)? onPartial,
    ChatMode mode = ChatMode.ask,
  }) async {
    final timings = <String, int>{};
    final start = Stopwatch()..start();
    onStage?.call(ChatStage.understanding);
    // The phone's emergency route must not wait for translation or generation.
    if (fastEmergency && isEmergency(question, question)) {
      final info = await understand(question, linker: linker);
      return ChatResponse(route: 'emergency', query: info, cards: cards);
    }
    final info = await understand(question, generator: llm, linker: linker);
    if (fastEmergency && info.emergency) {
      return ChatResponse(route: 'emergency', query: info, cards: cards);
    }
    if (!check && !info.emergency) {
      final reply = smallTalkReply(info.english);
      if (reply != null) {
        info.intent = 'small_talk';
        return ChatResponse(route: 'small_talk', query: info, answer: reply);
      }
    }
    _applyContext(info, history, identification, open: !check);
    mode = mode.forQuestion(emergency: info.emergency);
    if (mode != ChatMode.ask) info.notes.add('mode: ${mode.label.toLowerCase()}');
    timings['understand'] = start.elapsedMilliseconds;
    final response = ChatResponse(route: 'rag', query: info);
    if (info.emergency) {
      response.route = 'emergency';
      response.cards = cards;
    }
    if (info.intent == 'out_of_scope') {
      response.route = 'out_of_scope';
      response.answer = outOfScopeReply;
      return response;
    }

    onStage?.call(ChatStage.searching);
    var t = start.elapsedMilliseconds;
    final hits = retrieve(info, limit: check ? k : openK, mode: mode);
    timings['retrieve'] = start.elapsedMilliseconds - t;
    response.retrieved = [
      for (var n = 1; n <= hits.length; n++)
        {
          'n': n,
          'chunk_id': hits[n - 1].chunk.chunkId,
          'score': pyRound(hits[n - 1].score, 5),
          'source_id': hits[n - 1].chunk.sourceId,
          'boosts': hits[n - 1].boosts,
        },
    ];

    onStage?.call(ChatStage.writing);
    t = start.elapsedMilliseconds;
    if (!check) {
      await _streamUnchecked(response, info, hits, history, start, timings, t, onPartial, mode);
      return response;
    }
    var answer = '';
    try {
      if (hits.isNotEmpty) {
        answer = await llm.chat(buildMessages(info, hits, history: history));
        response.passagesSent = hits.length;
      }
    } on ChatLlmException catch (error) {
      answer = '';
      response.guardrail = {
        'passed': false,
        'violations': ['generator error: $error'],
      };
    }
    timings['generate'] = start.elapsedMilliseconds - t;

    GuardResult? result;
    List<int> cited;
    if (answer.isNotEmpty) {
      result = checkAnswer(answer, hits, language: info.language == 'en' ? 'en' : info.language);
      response.guardrail = {
        'passed': result.passed,
        'violations': result.violations,
        'removed_sentences': result.removed.length,
        'grounding': result.grounding,
      };
      cited = result.citations;
      answer = result.answer.isNotEmpty ? result.answer : answer;
    } else {
      cited = [];
      response.guardrail.putIfAbsent('passed', () => false);
      response.guardrail.putIfAbsent('violations', () => [hits.isNotEmpty ? 'no answer generated' : 'nothing retrieved']);
    }
    if (result == null || !result.passed) {
      answer = fallbackAnswer(hits);
      response.fallbackUsed = true;
      cited = [for (var n = 1; n <= (hits.length < 2 ? hits.length : 2); n++) n];
    }
    response.answer = answer;
    response.citations = _citationsFor(cited, hits);
    timings['total'] = start.elapsedMilliseconds;
    response.timingsMs = timings;
    return response;
  }

  static List<Map<String, dynamic>> _citationsFor(List<int> cited, List<Hit> hits) => [
    for (final n in cited)
      if (n >= 1 && n <= hits.length)
        {
          'n': n,
          'chunk_id': hits[n - 1].chunk.chunkId,
          'source_name': hits[n - 1].chunk.sourceName,
          'url': hits[n - 1].chunk.sourceUrl,
          'page': hits[n - 1].chunk.pageStart,
          'section': pyTail(hits[n - 1].chunk.sectionPath, 2).join(' > '),
          'published': hits[n - 1].chunk.published,
        },
  ];

  /// Generation without the safety check: the model's text goes to [onPartial] as it is written and is kept as it
  /// is. Sources are the `[n]` markers the model wrote that point at a retrieved passage. If the model is missing
  /// or fails before it writes anything, the extractive answer is used, as in checked mode. If it fails part-way,
  /// what was written stays and the guardrail record says it is incomplete.
  Future<void> _streamUnchecked(
    ChatResponse response,
    QueryInfo info,
    List<Hit> hits,
    List<Map<String, dynamic>> history,
    Stopwatch start,
    Map<String, int> timings,
    int generateStart,
    void Function(String partial)? onPartial,
    ChatMode mode,
  ) async {
    var answer = '';
    var failed = false;
    String? failure;
    // The open prompt and up to [openK] passages, trimmed to fit the model's window.
    hits = fitPassages(info, hits, history: history, open: true, mode: mode);
    if (hits.isNotEmpty) {
      response.passagesSent = hits.length;
      try {
        await for (final text in llm.chatStream(buildMessages(info, hits, history: history, open: true, mode: mode))) {
          answer = normaliseCitations(text, sent: hits.length);
          if (text.isNotEmpty) {
            timings.putIfAbsent('first_text', () => start.elapsedMilliseconds);
            onPartial?.call(answer);
          }
        }
      } on ChatLlmException catch (error) {
        failed = true;
        failure = error.toString();
      }
    }
    timings['generate'] = start.elapsedMilliseconds - generateStart;
    List<int> cited;
    if (answer.isEmpty) {
      answer = fallbackAnswer(hits);
      response.fallbackUsed = true;
      response.guardrail = {
        'checked': false,
        if (failed) 'error': failure,
      };
      cited = [for (var n = 1; n <= (hits.length < 2 ? hits.length : 2); n++) n];
    } else {
      response.guardrail = {'checked': false, if (failed) 'incomplete': true};
      cited = [];
      for (final match in _citationMark.allMatches(answer)) {
        final n = pyParseDigits(match.group(1)!);
        if (n >= 1 && n <= hits.length && !cited.contains(n)) cited.add(n);
      }
    }
    response.answer = answer;
    response.citations = _citationsFor(cited, hits);
    timings['total'] = start.elapsedMilliseconds;
    response.timingsMs = timings;
  }

  /// Resolve references before retrieval, preserving explicit names and intent.
  /// With [open] (safety check off) a question pointing at the photo ("what is this?", "is this dangerous?") uses the
  /// app's result first, and the result goes to the model as an APP RESULT with the app's verdict.
  void _applyContext(
    QueryInfo info,
    List<Map<String, dynamic>> history,
    Map<String, dynamic>? identification, {
    bool open = false,
  }) {
    if (info.intent == 'out_of_scope' || info.speciesIds.isNotEmpty || info.speciesGroups.isNotEmpty) return;
    if (open && identification != null && _pointing.hasMatch(info.english)) {
      final id = identification['species_id'];
      if (id is int && linker.species.containsKey(id)) {
        info.speciesIds = [id];
        info.appResult = _appResult(id, identification);
        info.notes.add('used the app result for the photo');
        return;
      }
    }
    if (!_referring.hasMatch(info.english)) return;
    var context = '';
    for (final turn in history.reversed) {
      if (turn['role'] == 'user') {
        final found = linker.link(turn['content'] as String);
        final groups = [
          for (final e in found.evidence)
            if (e.kind == 'group') e.alias,
        ];
        if (found.ids.isNotEmpty || groups.isNotEmpty) {
          info.speciesIds = found.ids;
          info.speciesGroups = groups;
          context = [...found.ids.map(linker.name), ...groups].join(' ');
          break;
        }
      }
    }
    if (context.isEmpty && identification != null) {
      final id = identification['species_id'];
      if (id is int && linker.species.containsKey(id)) {
        info.speciesIds = [id];
        if (open) info.appResult = _appResult(id, identification);
        context =
            'Classifier suggestion: ${linker.name(id)}. '
            'Confidence: ${_pyValue(identification['confidence'])}. '
            'Demo result: ${_pyValue(identification['is_demo'] ?? false)}. '
            'This is an uncertain model suggestion.';
      }
    }
    if (context.isEmpty && history.isNotEmpty) {
      for (final turn in history.reversed) {
        if (turn['role'] == 'user') {
          context = turn['content'] as String;
          break;
        }
      }
    }
    if (context.isNotEmpty) {
      info.english += '\nConversation context: ${pyHead(context, 800)}';
      info.original += '\nConversation context: ${pyHead(context, 800)}';
      info.notes.add('resolved conversational reference before retrieval');
    }
  }
}

/// How Python prints the values that reach the model prompt (None, True, False, 0.87).
String _pyValue(Object? value) => switch (value) {
  null => 'None',
  true => 'True',
  false => 'False',
  _ => '$value',
};

extension on ChatPipeline {
  /// "Coelognathus radiatus (no common name); app verdict: Not on the WHO list; confidence 82%."
  String _appResult(int id, Map<String, dynamic> identification) {
    final row = linker.species[id]!;
    final common = row['common'] as String?;
    final name = common == null ? '${row['species']}' : '$common (${row['species']})';
    final verdict = identification['verdict'];
    final confidence = identification['confidence'];
    final pct = confidence is num ? ', confidence ${(confidence * 100).round()}%' : '';
    final demo = identification['is_demo'] == true ? ' This was a demo result, not a real check.' : '';
    return 'The app identified the snake in the user\'s photo as $name'
        '${verdict == null ? '' : '. App verdict: $verdict'}$pct.$demo';
  }
}
