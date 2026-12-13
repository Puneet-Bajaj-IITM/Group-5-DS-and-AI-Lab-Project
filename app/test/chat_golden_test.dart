// Reproduces the golden fixtures that the Python reference (src/serpentguard/rag) wrote to
// test/fixtures/chat_golden.json: tokens, BM25, rankings, query understanding, species links, guardrails and
// whole-pipeline answers must agree with Python exactly (scores within 1e-9).
import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:serpentguard/chat/generate.dart' as generate;
import 'package:serpentguard/chat/guardrails.dart';
import 'package:serpentguard/chat/knowledge.dart';
import 'package:serpentguard/chat/llm.dart';
import 'package:serpentguard/chat/pipeline.dart';
import 'package:serpentguard/chat/query.dart' as query;
import 'package:serpentguard/chat/species.dart';
import 'package:serpentguard/chat/text_util.dart';

late Map<String, dynamic> golden;
late Map<String, dynamic> packJson;
late KnowledgePack pack;
late SpeciesLinker linker;

List<T> list<T>(Object? value) => (value as List).cast<T>();
Map<String, dynamic> map(Object? value) => value as Map<String, dynamic>;

void main() {
  setUpAll(() {
    golden = map(jsonDecode(File('test/fixtures/chat_golden.json').readAsStringSync()));
    final source = File('assets/chat/knowledge.json').readAsStringSync();
    packJson = map(jsonDecode(source));
    pack = KnowledgePack.parse(source);
    final species = list<Map<String, dynamic>>(jsonDecode(File('assets/species.json').readAsStringSync()));
    linker = SpeciesLinker(species, pack.aliases);
  });

  test('the pack is the one the goldens were made from', () {
    expect(map(golden['meta'])['built_from'], packJson['built_from']);
    expect(pack.chunks.length, pack.nChunks);
    expect(pack.cards.length, 4);
  });

  test('tokenize', () {
    final cases = list<Map<String, dynamic>>(golden['tokenize']);
    expect(cases.length, greaterThan(40));
    for (final c in cases) {
      expect(tokenize(c['input'] as String), list<String>(c['tokens']), reason: 'input: ${c['input']}');
    }
  });

  test('BM25 statistics, IDF floor and token digest', () {
    final g = map(golden['bm25']);
    final bm25 = pack.bm25;
    expect([bm25.k1, bm25.b, bm25.epsilon], [g['k1'], g['b'], g['epsilon']]);
    expect(bm25.corpusSize, g['corpus_size']);
    expect(bm25.avgdl, closeTo(g['avgdl'] as double, 1e-9));
    expect(bm25.averageIdf, closeTo(g['average_idf'] as double, 1e-9));
    expect(bm25.idf.length, g['vocab_size']);
    expect(bm25.docLen, list<int>(g['doc_len']));
    final floor = bm25.epsilon * bm25.averageIdf;
    expect(bm25.idf.values.where((v) => v == floor).length, g['n_floored_idf_equal_eps']);
    final dfs = <String, int>{};
    for (final freqs in bm25.docFreqs) {
      for (final word in freqs.keys) {
        dfs[word] = (dfs[word] ?? 0) + 1;
      }
    }
    expect(dfs.values.where((df) => df * 2 > bm25.corpusSize).length, g['n_negative_idf']);
    for (final row in list<Map<String, dynamic>>(g['idf'])) {
      expect(dfs[row['term']], row['df'], reason: row['term'] as String);
      expect(bm25.idf[row['term']], closeTo(row['idf'] as double, 1e-9), reason: row['term'] as String);
    }
    final digest = sha256.convert(utf8.encode([for (final c in pack.chunks) tokenize(c.embedText).join(' ')].join('\n')));
    expect(digest.toString(), g['tokens_sha256']);
  });

  test('query understanding (language, translation-free path, emergency, intent, species)', () async {
    final cases = list<Map<String, dynamic>>(golden['understand']);
    expect(cases.length, greaterThan(100));
    for (final c in cases) {
      final info = await query.understand(c['text'] as String, linker: linker);
      final reason = 'text: ${c['text']}';
      expect(info.language, c['language'], reason: reason);
      expect(info.english, c['english'], reason: reason);
      expect(info.translated, c['translated'], reason: reason);
      expect(info.intent, c['intent'], reason: reason);
      expect(info.emergency, c['emergency'], reason: reason);
      expect(info.speciesIds, list<int>(c['species_ids']), reason: reason);
      expect(info.speciesGroups, list<String>(c['groups']), reason: reason);
      expect(info.topics, list<String>(c['topics']), reason: reason);
      expect(info.notes, list<String>(c['notes']), reason: reason);
    }
  });

  test('species linker: folding, ids and evidence', () {
    final cases = list<Map<String, dynamic>>(golden['species_link']);
    expect(cases.length, greaterThan(100));
    for (final c in cases) {
      final text = c['text'] as String;
      expect(fold(text), c['folded'], reason: text);
      final link = linker.link(text);
      expect(link.ids, list<int>(c['species_ids']), reason: text);
      final evidence = [
        for (final e in link.evidence)
          {'alias': e.alias, if (e.speciesId != null) 'species_id': e.speciesId, if (e.speciesIds != null) 'species_ids': e.speciesIds, 'kind': e.kind},
      ];
      expect(jsonEncode(evidence), jsonEncode(c['evidence']), reason: text);
    }
  });

  test('search: BM25 ranking, boosts and scores', () {
    final cases = list<Map<String, dynamic>>(golden['search']);
    expect(cases.length, greaterThan(100));
    for (final c in cases) {
      final args = map(c['args']);
      expect(tokenize(args['query'] as String), list<String>(c['tokens']), reason: c['text'] as String);
      final hits = pack.search(
        args['query'] as String,
        k: args['k'] as int,
        speciesIds: list<int>(args['species_ids']),
        topics: list<String>(args['topics']),
      );
      final expected = list<Map<String, dynamic>>(c['hits']);
      expect([for (final h in hits) h.chunk.chunkId], [for (final h in expected) h['chunk_id']], reason: c['text'] as String);
      for (var i = 0; i < hits.length; i++) {
        expect(hits[i].score, closeTo(expected[i]['score'] as double, 1e-9), reason: '${c['text']} #$i');
        expect(hits[i].bm25Rank, expected[i]['bm25_rank'], reason: '${c['text']} #$i');
        expect(hits[i].boosts, map(expected[i]['boosts']), reason: '${c['text']} #$i');
      }
    }
  });

  group('guardrails', () {
    List<Hit> hitsFor(Map<String, dynamic> c) {
      if (c['hit_chunk_ids'] != null) {
        return [for (final id in list<String>(c['hit_chunk_ids'])) Hit(pack.byId[id]!, 1.0, null, {})];
      }
      var n = 0;
      return [
        for (final text in list<String>(c['hit_texts']))
          Hit(Chunk.fromJson({'chunk_id': 'c${n++}', 'text': text}), 1.0, null, {}),
      ];
    }

    test('check_answer', () {
      final cases = list<Map<String, dynamic>>(map(golden['guardrails'])['check']);
      expect(cases.length, 202);
      for (final c in cases) {
        final answer = c['answer'] as String;
        final result = checkAnswer(answer, hitsFor(c), language: c['language'] as String);
        final reason = 'answer: $answer';
        expect(result.passed, c['passed'], reason: reason);
        expect(result.answer, c['result_answer'], reason: reason);
        expect(result.violations, list<String>(c['violations']), reason: reason);
        expect(result.removed, list<String>(c['removed']), reason: reason);
        expect(result.citations, list<int>(c['citations']), reason: reason);
        expect(result.grounding, [for (final v in list<num>(c['grounding'])) v.toDouble()], reason: reason);
      }
    });

    test('fallback_answer', () {
      final cases = list<Map<String, dynamic>>(map(golden['guardrails'])['fallback']);
      expect(cases.length, 7);
      for (final c in cases) {
        expect(fallbackAnswer(hitsFor(c), maxSources: c['max_sources'] as int), c['text']);
      }
    });

    test('overlap_ratio', () {
      for (final c in list<Map<String, dynamic>>(map(golden['guardrails'])['overlap'])) {
        expect(overlapRatio(c['claim'] as String, c['evidence'] as String), closeTo(c['ratio'] as double, 1e-12));
      }
    });
  });

  test('pipeline: routing, prompts, guardrails and fallback end to end', () async {
    final cases = list<Map<String, dynamic>>(golden['pipeline']);
    expect(cases.length, 36);
    for (final c in cases) {
      final name = c['name'] as String;
      final input = map(c['input']);
      final llm = ScriptedLlm(replies: [
        for (final reply in list<Object>(input['replies']))
          if (reply is Map) (List<Map<String, String>> _) => throw ChatLlmException(reply['throw'] as String) else reply,
      ]);
      final pipeline = ChatPipeline(pack, linker, llm, k: input['k'] as int);
      final response = await pipeline.answer(
        input['question'] as String,
        history: list<Map<String, dynamic>>(input['history']),
        identification: input['identification'] == null ? null : map(input['identification']),
        fastEmergency: input['fast_emergency'] as bool,
      );
      final want = map(c['response']);
      expect(response.route, want['route'], reason: name);
      expect(jsonEncode(response.query.toJson()), jsonEncode(want['query']), reason: name);
      expect(response.answer, want['answer'], reason: name);
      expect(jsonEncode(response.citations), jsonEncode(want['citations']), reason: name);
      expect(response.fallbackUsed, want['fallback_used'], reason: name);
      expect([for (final card in response.cards) card['card_id']], list<String>(want['card_ids']), reason: name);
      expect(jsonEncode(response.guardrail), jsonEncode(want['guardrail']), reason: name);
      final retrieved = list<Map<String, dynamic>>(want['retrieved']);
      expect(response.retrieved.length, retrieved.length, reason: name);
      for (var i = 0; i < retrieved.length; i++) {
        expect(response.retrieved[i]['chunk_id'], retrieved[i]['chunk_id'], reason: name);
        expect(response.retrieved[i]['source_id'], retrieved[i]['source_id'], reason: name);
        expect(response.retrieved[i]['score'] as double, closeTo(retrieved[i]['score'] as double, 1e-9), reason: name);
        expect(response.retrieved[i]['boosts'], map(retrieved[i]['boosts']), reason: name);
      }
      expect(jsonEncode(llm.calls), jsonEncode(c['generator_calls']), reason: '$name: messages sent to the model');
    }
  });

  test('prompt constants and rules match the knowledge pack constants', () {
    final constants = map(packJson['constants']);
    final prompts = map(constants['prompts']);
    expect(generate.systemPrompt, prompts['system']);
    expect(generate.emergencyNote, prompts['emergency_note']);
    expect(query.translatePrompt, prompts['translate']);
    expect(outOfScopeReply, prompts['out_of_scope_reply']);
    expect(noSourcesFallback, prompts['no_sources_fallback']);
    expect(stopwords.toList()..sort(), list<String>(constants['stopwords']));
    expect(query.intentTopics, {for (final e in map(constants['intent_topics']).entries) e.key: list<String>(e.value)});
    expect(query.intentQueries, map(constants['intent_queries']).cast<String, String>());
    expect([for (final (name, pattern) in query.intentRuleSources) [name, pattern]], constants['intent_rules']);
    expect(query.languageNames, map(constants['language_names']).cast<String, String>());
    expect(groupGenera, {for (final e in map(constants['group_genera']).entries) e.key: list<String>(e.value)});
    expect(unsafeAdviceSources, map(map(constants['guardrails'])['unsafe_advice']).cast<String, String>());
    expect(groundingMin, map(constants['guardrails'])['grounding_min']);
    expect(minKeptShare, map(constants['guardrails'])['min_kept_share']);
    final search = map(constants['search']);
    expect(authorityPrior, map(search['authority_prior']));
    expect([speciesBoost, topicBoost], [search['species_boost'], search['topic_boost']]);
    expect(speciesCardSource, search['species_card_source']);
    final regexes = map(constants['regex_sources']);
    String source(String key) => map(regexes[key])['pattern'] as String;
    expect(query.hinglishSource, source('query.HINGLISH'));
    expect(query.personSource, source('query.PERSON'));
    expect(query.biteEventSource, source('query.BITE_EVENT'));
    expect(query.urgencySource, source('query.URGENCY'));
    expect(query.hypotheticalSource, source('query.HYPOTHETICAL'));
    expect(query.nativeBiteSource, source('query.NATIVE_BITE'));
    expect(query.romanBiteSource, source('query.ROMAN_BITE'));
    expect(citationSource, source('guardrails.CITATION'));
    expect(sentenceSplitSource, source('guardrails.SENTENCE_SPLIT'));
    expect(negationSource, source('guardrails.NEGATION'));
    expect(doseSource, source('guardrails.DOSE'));
    expect(refusalSource, source('guardrails.REFUSAL'));
    expect(referralSource, source('guardrails.REFERRAL'));
  });
}
