/// The chat pipeline. Port of src/serpentguard/rag/chat.py.
///
///     question
///       -> understand (language, translation, intent, emergency, species)
///       -> emergency?  pinned first-aid cards go first, verbatim from official sources (no LLM involved)
///       -> retrieve    BM25, filtered to lay-reader audiences and current documents
///       -> generate    grounded, cited answer in the user's language
///       -> guardrails  citations, unsafe advice, doses, grounding; on failure an extractive fallback replaces it
library;

import 'generate.dart';
import 'guardrails.dart';
import 'knowledge.dart';
import 'llm.dart';
import 'py_text.dart';
import 'query.dart';
import 'species.dart';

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

class ChatPipeline {
  ChatPipeline(this.pack, this.linker, this.llm, {List<Map<String, dynamic>>? cards, this.k = 5, this.filters = const Filters()})
    : cards = cards ?? pack.cards;

  final KnowledgePack pack;
  final SpeciesLinker linker;
  ChatLlm llm;
  final List<Map<String, dynamic>> cards;
  final int k;
  final Filters filters;

  List<Hit> retrieve(QueryInfo info) {
    var query = info.english;
    if (info.speciesIds.isNotEmpty) {
      // make the species explicit for the retriever too
      query += ' ${info.speciesIds.map(linker.name).join(' ')}';
    }
    return pack.search(query, k: k, filters: filters, speciesIds: info.speciesIds, topics: info.topics);
  }

  /// [identification] is the last captured snake as {species_id, confidence, is_demo} (or null).
  /// With [fastEmergency] a bite never waits for generation: the cards are the answer, as in the phone API.
  Future<ChatResponse> answer(
    String question, {
    List<Map<String, dynamic>> history = const [],
    Map<String, dynamic>? identification,
    bool fastEmergency = false,
    ChatStageCallback? onStage,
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
    _applyContext(info, history, identification);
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
    final hits = retrieve(info);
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
    var answer = '';
    try {
      if (hits.isNotEmpty) answer = await llm.chat(buildMessages(info, hits, history: history));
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
    response.citations = [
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
    timings['total'] = start.elapsedMilliseconds;
    response.timingsMs = timings;
    return response;
  }

  /// Resolve references before retrieval, preserving explicit names and intent.
  void _applyContext(QueryInfo info, List<Map<String, dynamic>> history, Map<String, dynamic>? identification) {
    if (info.intent == 'out_of_scope' || info.speciesIds.isNotEmpty || info.speciesGroups.isNotEmpty) return;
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
