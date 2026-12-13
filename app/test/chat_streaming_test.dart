// Unchecked (streamed) answers, the cleaning of half-written thought blocks, and the Safety check setting.
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:serpentguard/chat/chat_engine.dart';
import 'package:serpentguard/chat/gemma_llm.dart';
import 'package:serpentguard/chat/generate.dart';
import 'package:serpentguard/chat/guardrails.dart';
import 'package:serpentguard/chat/knowledge.dart';
import 'package:serpentguard/chat/llm.dart';
import 'package:serpentguard/chat/model_manager.dart';
import 'package:serpentguard/chat/pipeline.dart';
import 'package:serpentguard/chat/query.dart';
import 'package:serpentguard/chat/species.dart';
import 'package:serpentguard/models/chat.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// Writes some text, then fails.
class _FailsAfterText implements ChatLlm {
  _FailsAfterText(this.text);
  final String text;
  int streams = 0;

  @override
  String get name => 'fails-after-text';

  @override
  Future<String> chat(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512}) =>
      Future.error(const ChatLlmException('boom'));

  @override
  Stream<String> chatStream(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512}) async* {
    streams++;
    yield text.substring(0, 10);
    yield text;
    throw const ChatLlmException('the on-device model took too long');
  }
}

void main() {
  late KnowledgePack pack;
  late SpeciesLinker linker;
  const question = 'how to prevent krait bites at night';
  // The first sentence cites nothing and is unsafe-looking for checkAnswer; the checked pipeline would drop it.
  const raw = 'Apply a tourniquet above the bite [1]. Keep your bed off the floor [2]. Sleep under a net [9].';
  // What the chat shows: the mark for source 9, which was never sent, is dropped.
  const shown = 'Apply a tourniquet above the bite [1]. Keep your bed off the floor [2]. Sleep under a net.';

  setUpAll(() {
    final source = File('assets/chat/knowledge.json').readAsStringSync();
    pack = KnowledgePack.parse(source);
    final species = (jsonDecode(File('assets/species.json').readAsStringSync()) as List).cast<Map<String, dynamic>>();
    linker = SpeciesLinker(species, pack.aliases);
  });

  group('unchecked pipeline', () {
    test('streams growing snapshots and keeps the model text as written', () async {
      final llm = ScriptedLlm(replies: [raw]);
      final pipeline = ChatPipeline(pack, linker, llm);
      final partials = <String>[];
      final response = await pipeline.answer(question, check: false, onPartial: partials.add);

      expect(llm.calls, hasLength(1));
      expect(partials.length, greaterThan(2));
      for (var i = 1; i < partials.length; i++) {
        expect(partials[i].length, greaterThan(partials[i - 1].length));
        expect(partials[i].startsWith(partials[i - 1]), isTrue);
      }
      expect(partials.last, shown);
      expect(response.answer, shown);
      // checkAnswer would not have let this answer through unchanged
      expect(checkAnswer(raw, pipeline.retrieve(response.query)).answer, isNot(raw));
      expect([for (final c in response.citations) c['n']], [1, 2]); // [9] is out of range
      expect(response.fallbackUsed, isFalse);
      expect(response.guardrail, {'checked': false});
      expect(response.timingsMs.keys, containsAll(['understand', 'retrieve', 'generate', 'first_text', 'total']));
    });

    test('citations keep the order of first appearance and drop repeats', () async {
      final llm = ScriptedLlm(replies: ['Use a torch [2]. Wear boots [1]. Again [2] and [1] [3].']);
      final response = await ChatPipeline(pack, linker, llm).answer(question, check: false);
      expect([for (final c in response.citations) c['n']], [2, 1, 3]);
      expect(response.citations.first['chunk_id'], response.retrieved[1]['chunk_id']);
    });

    test('no model installed: the extractive answer, as in checked mode', () async {
      final streamed = await ChatPipeline(pack, linker, const NoModelLlm()).answer(question, check: false);
      final checked = await ChatPipeline(pack, linker, const NoModelLlm()).answer(question);
      expect(streamed.fallbackUsed, isTrue);
      expect(streamed.answer, checked.answer);
      expect(jsonEncode(streamed.citations), jsonEncode(checked.citations));
      expect(streamed.guardrail['checked'], isFalse);
      expect(streamed.timingsMs.containsKey('first_text'), isFalse);
    });

    test('an empty answer falls back to the sources', () async {
      final response = await ChatPipeline(pack, linker, ScriptedLlm(replies: [''])).answer(question, check: false);
      expect(response.fallbackUsed, isTrue);
      expect(response.answer, startsWith('Here is what the official sources say:'));
    });

    test('an error after some text keeps that text and marks it incomplete', () async {
      final llm = _FailsAfterText(raw);
      final partials = <String>[];
      final response = await ChatPipeline(pack, linker, llm).answer(question, check: false, onPartial: partials.add);
      expect(llm.streams, 1);
      expect(partials, [raw.substring(0, 10), shown]);
      expect(response.answer, shown);
      expect(response.fallbackUsed, isFalse);
      expect(response.guardrail, {'checked': false, 'incomplete': true});
      expect([for (final c in response.citations) c['n']], [1, 2]);
    });

    test('out of scope questions never reach the model in either mode', () async {
      for (final check in [true, false]) {
        final llm = ScriptedLlm();
        final response = await ChatPipeline(pack, linker, llm).answer('who won the cricket match', check: check);
        expect(response.route, 'out_of_scope', reason: 'check: $check');
        expect(response.answer, outOfScopeReply);
        expect(llm.calls, isEmpty);
      }
    });

    test('emergencies return the cards and never call the model in either mode', () async {
      for (final check in [true, false]) {
        final llm = ScriptedLlm();
        final partials = <String>[];
        final response = await ChatPipeline(pack, linker, llm).answer(
          'A snake just bit my father on the leg, what do we do?',
          fastEmergency: true,
          check: check,
          onPartial: partials.add,
        );
        expect(response.route, 'emergency', reason: 'check: $check');
        expect(response.cards, isNotEmpty);
        expect(llm.calls, isEmpty);
        expect(partials, isEmpty);
      }
    });

    test('checked mode does not stream', () async {
      final partials = <String>[];
      await ChatPipeline(pack, linker, ScriptedLlm(replies: [raw])).answer(question, onPartial: partials.add);
      expect(partials, isEmpty);
    });
  });

  group('prompts and passages', () {
    test('the open prompt is used only when the check is off, and the checked messages are the strict ones', () async {
      final open = ScriptedLlm(replies: [raw]);
      await ChatPipeline(pack, linker, open).answer(question, check: false);
      final checked = ScriptedLlm(replies: [raw]);
      final pipeline = ChatPipeline(pack, linker, checked);
      final response = await pipeline.answer(question);

      final openSystem = open.calls.single.first['content']!;
      final strictSystem = checked.calls.single.first['content']!;
      expect(openSystem, openSystemPrompt.replaceAll('{language}', 'English'));
      expect(strictSystem, systemPrompt.replaceAll('{language}', 'English'));
      expect(strictSystem, contains('Answer ONLY from the numbered SOURCES'));
      expect(openSystem, contains('(general knowledge)'));
      expect(strictSystem, isNot(contains('general knowledge')));
      // checked mode sends exactly what buildMessages always built (five passages)
      final hits = pipeline.retrieve(response.query);
      expect(hits, hasLength(5));
      expect(jsonEncode(checked.calls.single), jsonEncode(buildMessages(response.query, hits)));
      expect(jsonEncode(buildMessages(response.query, hits, open: false)), jsonEncode(buildMessages(response.query, hits)));
    });

    test('the open prompt keeps the safety rules and the language line', () {
      for (final needle in ['tourniquet', 'cut or suck', 'catch, handle or kill', 'DRAFT or SUPERSEDED', 'doses', 'nearest hospital', '{language}']) {
        expect(openSystemPrompt, contains(needle), reason: needle);
      }
    });

    test('five passages are retrieved when checking and eight when not', () async {
      final checked = await ChatPipeline(pack, linker, ScriptedLlm(replies: [raw])).answer(question);
      expect(checked.retrieved, hasLength(5));
      expect(checked.passagesSent, 5);
      final llm = ScriptedLlm(replies: [raw]);
      final response = await ChatPipeline(pack, linker, llm).answer(question, check: false);
      expect(response.retrieved, hasLength(8));
      expect(response.passagesSent, lessThanOrEqualTo(8));
      expect(response.passagesSent, greaterThan(5));
      final user = llm.calls.single.last['content']!;
      expect(user, contains('there are ${response.passagesSent}, numbered 1 to ${response.passagesSent}'));
      expect(estimateTokens(llm.calls.single), lessThanOrEqualTo(promptTokenBudget));
    });

    test('the lowest-ranked passages are dropped first, and never below three', () async {
      final pipeline = ChatPipeline(pack, linker, const NoModelLlm());
      final info = (await ChatPipeline(pack, linker, ScriptedLlm(replies: [raw])).answer(question, check: false)).query;
      final hits = pipeline.retrieve(info, limit: 8);
      expect(hits, hasLength(8));
      expect(fitPassages(info, hits, open: true), hasLength(lessThanOrEqualTo(8)));
      final sixFit = estimateTokens(buildMessages(info, hits.take(6).toList(), open: true));
      final fitted = fitPassages(info, hits, open: true, budget: sixFit);
      expect(fitted, hasLength(6));
      expect([for (final h in fitted) h.chunk.chunkId], [for (final h in hits.take(6)) h.chunk.chunkId]);
      expect(estimateTokens(buildMessages(info, fitted, open: true)), lessThanOrEqualTo(sixFit));
      expect(fitPassages(info, hits, open: true, budget: 1), hasLength(3));
      // a long conversation leaves less room for passages
      final history = [
        for (var i = 0; i < 4; i++) {'role': i.isEven ? 'user' : 'assistant', 'content': 'x' * 800},
      ];
      expect(
        fitPassages(info, hits, history: history, open: true, budget: sixFit).length,
        lessThan(fitted.length),
      );
    });

    test('citations may point at any passage that was sent, and not beyond', () async {
      final llm = ScriptedLlm(replies: ['Answer [1] [7] [9].']);
      final response = await ChatPipeline(pack, linker, llm).answer(question, check: false);
      expect(response.passagesSent, 8);
      expect([for (final c in response.citations) c['n']], [1, 7]);
    });

    test('isRefusal recognises an "I do not know" answer', () {
      expect(isRefusal(noSourcesFallback), isTrue);
      expect(isRefusal("I don't have reliable information on that."), isTrue);
      expect(isRefusal('Keep your distance and call a rescuer [1].'), isFalse);
    });
  });

  group('LLM doubles', () {
    test('ScriptedLlm.chatStream records the call and emits cumulative pieces', () async {
      final llm = ScriptedLlm(replies: ['one two three']);
      final pieces = await llm.chatStream([
        {'role': 'user', 'content': 'hi'},
      ]).toList();
      expect(pieces, ['one', 'one two', 'one two three']);
      expect(llm.calls, hasLength(1));
    });

    test('NoModelLlm.chatStream fails with the not-installed error', () async {
      await expectLater(const NoModelLlm().chatStream(const []).toList(), throwsA(isA<ChatLlmException>()));
    });
  });

  group('GemmaLlm.cleanPartial', () {
    test('plain text is untouched (apart from the ends)', () {
      expect(GemmaLlm.cleanPartial('Keep calm. [1]'), 'Keep calm. [1]');
      expect(GemmaLlm.cleanPartial('  a < b and c > d '), 'a < b and c > d');
    });

    test('a closed think block is removed', () {
      expect(GemmaLlm.cleanPartial('<think>plan</think>Answer [1]'), 'Answer [1]');
      expect(GemmaLlm.cleanPartial('<|channel>thought\nplan<channel|>Answer'), 'Answer');
    });

    test('an unclosed think block is cut', () {
      expect(GemmaLlm.cleanPartial('Hello <think>still thinking'), 'Hello');
      expect(GemmaLlm.cleanPartial('<think>still thinking'), '');
      expect(GemmaLlm.cleanPartial('<think>a</think>Done <THINK>more'), 'Done');
    });

    test('an unclosed thought channel is cut', () {
      expect(GemmaLlm.cleanPartial('Hi <|channel>thought\nplan so far'), 'Hi');
      expect(GemmaLlm.cleanPartial('Hi <|channel>thou'), 'Hi');
    });

    test('an opening tag that is still arriving is cut', () {
      expect(GemmaLlm.cleanPartial('Hi <thi'), 'Hi');
      expect(GemmaLlm.cleanPartial('Hi <'), 'Hi');
    });

    test('a finished text keeps a trailing < but still cuts a thought block that never closed', () {
      expect(GemmaLlm.cleanPartial('a <', finished: true), 'a <');
      expect(GemmaLlm.cleanPartial('Answer <think>never closed', finished: true), 'Answer');
      expect(GemmaLlm.cleanPartial('Answer <|channel>thought\nnever closed', finished: true), 'Answer');
    });

    test('a thought channel with Windows line ends is removed', () {
      const text = '<|channel>thought\r\nplan<channel|>Answer';
      expect(GemmaLlm.cleanReply(text), 'Answer');
      expect(GemmaLlm.cleanPartial(text), 'Answer');
    });

    test('the finished text equals cleanReply', () {
      const full = '<think>x</think> Answer one. [1]\n<|channel>thought\ny<channel|>Two. [2] ';
      expect(GemmaLlm.cleanPartial(full), GemmaLlm.cleanReply(full));
    });
  });

  group('safety check setting', () {
    ChatEngine engine() => ChatEngine(
      models: ChatModelManager(searchDirs: () async => [], downloadDir: () async => throw StateError('no')),
    );

    setUp(() => SharedPreferences.setMockInitialValues({}));

    test('is off by default', () async {
      final e = engine();
      expect(e.safetyCheck, isFalse);
      await e.loadSettings();
      expect(e.safetyCheck, isFalse);
    });

    test('is saved and read back', () async {
      final first = engine();
      var notified = 0;
      first.addListener(() => notified++);
      await first.setSafetyCheck(true);
      expect(first.safetyCheck, isTrue);
      expect(notified, greaterThan(0));
      expect((await SharedPreferences.getInstance()).getBool('chat.safety_check'), isTrue);

      final second = engine();
      await second.loadSettings();
      expect(second.safetyCheck, isTrue);
      await second.setSafetyCheck(false);
      final third = engine();
      await third.loadSettings();
      expect(third.safetyCheck, isFalse);
    });
  });

  group('ChatReply json', () {
    test('checked is saved', () {
      final json = const ChatReply(answer: 'a', route: 'rag', checked: false).toJson();
      expect(json['checked'], isFalse);
      expect(ChatReply.fromJson(json).checked, isFalse);
      expect(ChatReply.fromJson(const ChatReply(answer: 'a', route: 'rag').toJson()).checked, isTrue);
    });

    test('replies saved before the setting existed count as checked', () {
      final reply = ChatReply.fromJson({'answer': 'a', 'route': 'rag'});
      expect(reply.checked, isTrue);
    });
  });

  group('answer style (safety check off)', () {
    final capture = {'species_id': 25, 'confidence': 0.82, 'is_demo': false, 'verdict': 'Not on the WHO list'};

    test('"snake stung" and "stung by a snake" are bites', () {
      expect(isEmergency('snake stung', 'snake stung'), isTrue);
      expect(isEmergency('I was stung by a cobra', 'I was stung by a cobra'), isTrue);
      expect(isEmergency('do snakes sting?', 'do snakes sting?'), isFalse);
    });

    test('small talk gets a short reply without the model, only when unchecked', () async {
      final llm = ScriptedLlm(defaultReply: 'model text');
      final pipeline = ChatPipeline(pack, linker, llm);
      final hi = await pipeline.answer('hi', check: false);
      expect(hi.route, 'small_talk');
      expect(hi.answer, greetingReply);
      expect((await pipeline.answer('thank you!', check: false)).answer, thanksReply);
      expect(llm.calls, isEmpty);
      expect(smallTalkReply('hi, is a krait dangerous?'), isNull);
      expect((await pipeline.answer('hi', check: true)).route, isNot('small_talk'));
    });

    test('a question about the photo sends the app result with its verdict; checked mode does not', () async {
      final llm = ScriptedLlm(defaultReply: 'It is a trinket snake [1].');
      final pipeline = ChatPipeline(pack, linker, llm);
      await pipeline.answer('what is this?', identification: capture, check: false);
      final user = llm.calls.last.last['content']!;
      expect(user, contains('APP RESULT:'));
      expect(user, contains('App verdict: Not on the WHO list'));
      expect(user, contains('confidence 82%'));
      await pipeline.answer('is it venomous?', identification: capture, check: true);
      expect(llm.calls.last.last['content'], isNot(contains('APP RESULT')));
    });

    test('a bitten animal is sent to a vet, a person to a hospital', () async {
      final llm = ScriptedLlm(defaultReply: 'Go now [1].');
      final pipeline = ChatPipeline(pack, linker, llm);
      await pipeline.answer('my dog was bitten by a snake', check: false);
      expect(llm.calls.last.last['content'], contains(animalEmergencyNote));
      await pipeline.answer('a snake bit my son', check: false);
      expect(llm.calls.last.last['content'], contains(openEmergencyNote));
      await pipeline.answer('a snake bit my son', check: true);
      expect(llm.calls.last.last['content'], contains(emergencyNote));
    });

    test('source marks are tidied for the chips', () {
      expect(normaliseCitations('Seal holes [1, 2, 8]. Trim plants [3,4].'), 'Seal holes [1][2][8]. Trim plants [3][4].');
      expect(normaliseCitations('Name [APP RESULT]. Fact [2] [37].', sent: 8), 'Name. Fact [2].');
    });
  });
}

