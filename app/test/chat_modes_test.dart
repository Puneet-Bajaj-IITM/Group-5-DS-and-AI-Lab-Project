// Chat modes (Ask, First aid, Learn): retrieval, prompt line, bite questions, the saved setting and the screen.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:serpentguard/app.dart';
import 'package:serpentguard/chat/chat_engine.dart';
import 'package:serpentguard/chat/chat_mode.dart';
import 'package:serpentguard/chat/generate.dart';
import 'package:serpentguard/chat/knowledge.dart';
import 'package:serpentguard/chat/llm.dart';
import 'package:serpentguard/chat/model_manager.dart';
import 'package:serpentguard/chat/pipeline.dart';
import 'package:serpentguard/chat/query.dart';
import 'package:serpentguard/chat/species.dart';
import 'package:serpentguard/models/chat.dart';
import 'package:serpentguard/screens/chat_screen.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// An engine that answers from a script instead of the knowledge pack and the model.
class _ScriptedEngine extends ChatEngine {
  _ScriptedEngine({this.route = 'rag'})
    : super(models: ChatModelManager(searchDirs: () async => [], downloadDir: () async => throw StateError('no')));

  final String route;
  int asked = 0;

  @override
  Future<void> prepare() {
    unawaited(loadSettings());
    return models.refresh();
  }

  @override
  Future<ChatReply> answer(
    String question, {
    List<Map<String, dynamic>> history = const [],
    Map<String, dynamic>? identification,
    void Function(String status)? onStatus,
    void Function(String partial)? onPartial,
  }) async {
    asked++;
    return ChatReply(answer: 'Go to hospital now.', route: route);
  }

  @override
  Future<void> warmUp() async {}

  @override
  Future<void> unloadModel() async {}
}

const _drugOnly = {'antivenom', 'supportive_treatment', 'diagnosis_tests'};

bool _drugOnlyChunk(Chunk chunk) => chunk.topics.isNotEmpty && chunk.topics.every(_drugOnly.contains);

void main() {
  late KnowledgePack pack;
  late SpeciesLinker linker;

  setUpAll(() {
    pack = KnowledgePack.parse(File('assets/chat/knowledge.json').readAsStringSync());
    final species = (jsonDecode(File('assets/species.json').readAsStringSync()) as List).cast<Map<String, dynamic>>();
    linker = SpeciesLinker(species, pack.aliases);
  });

  Future<QueryInfo> info(String question) => understand(question, linker: linker);
  ChatPipeline pipeline([ChatLlm? llm]) => ChatPipeline(pack, linker, llm ?? const NoModelLlm());
  List<String> ids(List<Hit> hits) => [for (final h in hits) h.chunk.chunkId];

  group('retrieval', () {
    test('Ask is the retrieval it always was', () async {
      for (final question in ['how to prevent krait bites at night', 'is the common krait dangerous', 'tell me about snakes']) {
        final q = await info(question);
        final plain = pipeline().retrieve(q);
        final ask = pipeline().retrieve(q, mode: ChatMode.ask);
        expect(ids(ask), ids(plain), reason: question);
        expect([for (final h in ask) h.score], [for (final h in plain) h.score]);
      }
    });

    test('First aid boosts first aid and referral passages and leaves out drug-only ones', () async {
      // "tell me about snakes" has no topic of its own, so any topic boost comes from the mode
      final q = await info('tell me about snakes');
      expect(q.topics, isEmpty);
      final ask = pipeline().retrieve(q, limit: 10);
      expect(ask.where((h) => h.boosts.containsKey('topic')), isEmpty);
      final firstAid = pipeline().retrieve(q, limit: 10, mode: ChatMode.firstAid);
      expect(firstAid, isNotEmpty);
      for (final hit in firstAid) {
        final boosted = hit.boosts.containsKey('topic');
        expect(boosted, hit.chunk.topics.any(ChatMode.firstAid.topics.contains), reason: hit.chunk.chunkId);
        expect(_drugOnlyChunk(hit.chunk), isFalse, reason: hit.chunk.chunkId);
      }
      expect(firstAid.any((h) => h.chunk.topics.contains('first_aid') || h.chunk.topics.contains('referral')), isTrue);
    });

    test('First aid drops passages that are only about antivenom and hospital treatment', () async {
      final q = await info('what is the treatment for envenoming with antivenom');
      final ask = pipeline().retrieve(q, limit: 10);
      expect(ask.any((h) => _drugOnlyChunk(h.chunk)), isTrue, reason: 'the question should find drug-only passages');
      final firstAid = pipeline().retrieve(q, limit: 10, mode: ChatMode.firstAid);
      expect(firstAid, isNotEmpty);
      expect(firstAid.any((h) => _drugOnlyChunk(h.chunk)), isFalse);
      // A passage that also has another topic stays.
      final mixed = pack.chunks.where((c) => c.topics.length > 1 && c.topics.any(_drugOnly.contains) && !_drugOnlyChunk(c));
      expect(mixed, isNotEmpty);
      expect(const Filters().excludingOnlyTopics(_drugOnly).allows(mixed.first), isTrue);
      expect(const Filters().excludingOnlyTopics(_drugOnly).allows(pack.chunks.firstWhere(_drugOnlyChunk)), isFalse);
      expect(const Filters().allows(pack.chunks.firstWhere((c) => _drugOnlyChunk(c) && c.audience == 'public')), isTrue);
    });

    test('Learn boosts species, prevention, rescue, legal and epidemiology passages', () async {
      final q = await info('tell me about snakes');
      final learn = pipeline().retrieve(q, limit: 10, mode: ChatMode.learn);
      expect(learn, isNotEmpty);
      for (final hit in learn) {
        expect(hit.boosts.containsKey('topic'), hit.chunk.topics.any(ChatMode.learn.topics.contains), reason: hit.chunk.chunkId);
      }
      expect(learn.any((h) => h.boosts.containsKey('topic')), isTrue);
      // the question's own topics stay: a prevention question keeps its boost in every mode
      final prevention = await info('how to prevent snakes near the house');
      expect(prevention.topics, contains('prevention'));
      for (final mode in ChatMode.values) {
        final hits = pipeline().retrieve(prevention, mode: mode);
        expect(hits.any((h) => h.chunk.topics.contains('prevention') && h.boosts.containsKey('topic')), isTrue, reason: mode.key);
      }
      expect(prevention.topics, ['prevention'], reason: 'retrieve does not change the question info');
    });

    test('Learn is not first aid: it keeps drug passages that match the question', () async {
      final q = await info('what is the treatment for envenoming with antivenom');
      expect(pipeline().retrieve(q, limit: 10, mode: ChatMode.learn).any((h) => _drugOnlyChunk(h.chunk)), isTrue);
    });
  });

  group('a bite is first aid in every mode', () {
    const bite = 'a snake bit my son, his leg is swelling';

    test('Learn and First aid answer a bite the same way', () async {
      final learn = ScriptedLlm(defaultReply: 'Go now [1].');
      final aid = ScriptedLlm(defaultReply: 'Go now [1].');
      final a = await pipeline(learn).answer(bite, check: false, mode: ChatMode.learn);
      final b = await pipeline(aid).answer(bite, check: false, mode: ChatMode.firstAid);
      expect(a.route, 'emergency');
      expect(a.retrieved.map((r) => r['chunk_id']), b.retrieved.map((r) => r['chunk_id']));
      expect(learn.calls.single.last['content'], aid.calls.single.last['content']);
      expect(learn.calls.single.last['content'], contains(ChatMode.firstAid.promptLine!));
      expect(learn.calls.single.last['content'], isNot(contains('MODE: Learn')));
      for (final r in a.retrieved) {
        expect(_drugOnlyChunk(pack.byId[r['chunk_id']]!), isFalse);
      }
    });

    test('the emergency cards and the stop of the model still come first', () async {
      for (final mode in ChatMode.values) {
        final llm = ScriptedLlm();
        final response = await pipeline(llm).answer(bite, fastEmergency: true, check: false, mode: mode);
        expect(response.route, 'emergency', reason: mode.key);
        expect(response.cards, isNotEmpty);
        expect(llm.calls, isEmpty);
      }
    });

    test('Ask is untouched: a bite there already uses the first aid topics and the emergency note', () async {
      final llm = ScriptedLlm(defaultReply: 'Go now [1].');
      final asked = await pipeline(llm).answer(bite, check: false);
      final explicit = await pipeline(llm).answer(bite, check: false, mode: ChatMode.ask);
      expect(asked.query.topics, containsAll(['first_aid', 'referral']));
      expect(explicit.query.notes, asked.query.notes);
      expect(llm.calls.first.last['content'], isNot(contains('MODE:')));
      expect(llm.calls.first.last['content'], contains(openEmergencyNote));
    });
  });

  group('the mode line', () {
    const question = 'how do I keep snakes out of my home';

    test('is in the open prompt, once, before the sources', () async {
      for (final mode in [ChatMode.firstAid, ChatMode.learn]) {
        final llm = ScriptedLlm(defaultReply: 'Seal holes [1].');
        await pipeline(llm).answer(question, check: false, mode: mode);
        final user = llm.calls.single.last['content']!;
        final line = mode.promptLine!;
        expect(RegExp(RegExp.escape(line)).allMatches(user), hasLength(1), reason: mode.key);
        expect(user.indexOf(line), lessThan(user.indexOf('SOURCES (')));
        expect(user.indexOf(line), lessThan(user.indexOf('QUESTION:')));
        expect(llm.calls.single.first['content'], openSystemPrompt.replaceAll('{language}', 'English'));
      }
      expect(ChatMode.firstAid.promptLine, contains('108 or 112'));
      expect(ChatMode.learn.promptLine, startsWith('MODE: Learn.'));
    });

    test('Ask adds nothing', () async {
      final llm = ScriptedLlm(defaultReply: 'Seal holes [1].');
      await pipeline(llm).answer(question, check: false);
      expect(llm.calls.single.last['content'], isNot(contains('MODE:')));
    });

    test('the checked messages are the same in every mode', () async {
      for (final mode in ChatMode.values) {
        final llm = ScriptedLlm(defaultReply: 'Seal holes [1].');
        final p = pipeline(llm);
        final response = await p.answer(question, mode: mode);
        final sent = llm.calls.single;
        expect(jsonEncode(sent), isNot(contains('MODE:')), reason: mode.key);
        expect(sent.first['content'], systemPrompt.replaceAll('{language}', 'English'));
        expect(response.retrieved, hasLength(5));
      }
      final q = await info(question);
      final hits = pipeline().retrieve(q);
      expect(jsonEncode(buildMessages(q, hits, mode: ChatMode.learn)), jsonEncode(buildMessages(q, hits)));
    });

    test('checked Ask retrieves exactly what it did before modes', () async {
      final llm = ScriptedLlm(defaultReply: 'Seal holes [1].');
      final p = pipeline(llm);
      final response = await p.answer(question);
      expect(ids(p.retrieve(response.query)), [for (final r in response.retrieved) r['chunk_id']]);
      expect(response.query.notes.where((n) => n.startsWith('mode')), isEmpty);
    });
  });

  group('the saved mode', () {
    ChatEngine engine() => ChatEngine(
      models: ChatModelManager(searchDirs: () async => [], downloadDir: () async => throw StateError('no')),
    );

    setUp(() => SharedPreferences.setMockInitialValues({}));

    test('is Ask by default', () async {
      final e = engine();
      expect(e.mode, ChatMode.ask);
      await e.loadSettings();
      expect(e.mode, ChatMode.ask);
    });

    test('is saved under chat.mode and read back', () async {
      final first = engine();
      var notified = 0;
      first.addListener(() => notified++);
      await first.setMode(ChatMode.learn);
      expect(first.mode, ChatMode.learn);
      expect(notified, greaterThan(0));
      expect((await SharedPreferences.getInstance()).getString('chat.mode'), 'learn');
      final second = engine();
      await second.loadSettings();
      expect(second.mode, ChatMode.learn);
      await second.setMode(ChatMode.firstAid);
      expect((await SharedPreferences.getInstance()).getString('chat.mode'), 'first_aid');
      final third = engine();
      await third.loadSettings();
      expect(third.mode, ChatMode.firstAid);
      await third.setMode(ChatMode.ask);
      expect((await SharedPreferences.getInstance()).getString('chat.mode'), 'ask');
    });

    test('an unknown saved value means Ask, and the safety check is not touched', () async {
      SharedPreferences.setMockInitialValues({'chat.mode': 'surprise', 'chat.safety_check': true});
      final e = engine();
      await e.loadSettings();
      expect(e.mode, ChatMode.ask);
      expect(e.safetyCheck, isTrue);
      await e.setMode(ChatMode.learn);
      expect(e.safetyCheck, isTrue);
    });

    test('a choice made before the settings were read is kept', () async {
      SharedPreferences.setMockInitialValues({'chat.mode': 'learn'});
      final e = engine();
      await e.setMode(ChatMode.firstAid);
      await e.loadSettings();
      expect(e.mode, ChatMode.firstAid);
    });

    test('a changed mode after dispose does not notify', () async {
      final e = engine();
      await e.loadSettings();
      e.dispose();
      await e.setMode(ChatMode.learn);
      expect((await SharedPreferences.getInstance()).getString('chat.mode'), 'learn');
    });
  });

  group('on the screen', () {
    setUp(() => SharedPreferences.setMockInitialValues({}));

    Future<void> open(WidgetTester tester, ChatEngine engine) async {
      // tall enough for every starter question to be built
      tester.view.physicalSize = const Size(800, 2400);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      await tester.pumpWidget(
        MaterialApp(theme: SerpentGuardApp.theme(Brightness.light), home: ChatScreen(engine: engine)),
      );
      await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 100)));
      await tester.pump();
    }

    Future<void> choose(WidgetTester tester, String label) async {
      await tester.tap(find.descendant(of: find.byType(SegmentedButton<ChatMode>), matching: find.text(label)));
      await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 50)));
      await tester.pump();
    }

    const askChip = 'I saw a snake near my house';
    const aidChip = 'Someone was bitten — what now?';
    const learnChip = 'What are the Big Four snakes?';

    testWidgets('the segmented control switches the starter questions', (tester) async {
      final engine = _ScriptedEngine();
      await open(tester, engine);
      expect(find.byType(SegmentedButton<ChatMode>), findsOneWidget);
      for (final label in ['Ask', 'First aid', 'Learn']) {
        expect(find.descendant(of: find.byType(SegmentedButton<ChatMode>), matching: find.text(label)), findsOneWidget);
      }
      expect(find.text(askChip), findsOneWidget);
      expect(find.text(aidChip), findsNothing);

      await choose(tester, 'First aid');
      expect(engine.mode, ChatMode.firstAid);
      expect(find.text(askChip), findsNothing);
      for (final chip in [
        aidChip,
        'What should I not do after a bite?',
        'Which signs to watch on the way to hospital?',
        'What should I tell the hospital?',
      ]) {
        expect(find.text(chip), findsOneWidget, reason: chip);
      }

      await choose(tester, 'Learn');
      expect(engine.mode, ChatMode.learn);
      expect(find.text(aidChip), findsNothing);
      for (final chip in [
        learnChip,
        'How do I tell a krait from a wolf snake?',
        'How do I keep snakes out of my home?',
        'Is it legal to kill a snake in India?',
        'What are common snake myths in India?',
      ]) {
        expect(find.text(chip), findsOneWidget, reason: chip);
      }

      await choose(tester, 'Ask');
      expect(find.text(askChip), findsOneWidget);
      expect((await SharedPreferences.getInstance()).getString('chat.mode'), 'ask');
    });

    testWidgets('the saved mode is shown when the chat opens', (tester) async {
      SharedPreferences.setMockInitialValues({'chat.mode': 'learn'});
      await open(tester, _ScriptedEngine());
      expect(find.text(learnChip), findsOneWidget);
      final selected = tester.widget<SegmentedButton<ChatMode>>(find.byType(SegmentedButton<ChatMode>)).selected;
      expect(selected, {ChatMode.learn});
    });

    testWidgets('a bite switches the chat to First aid', (tester) async {
      final engine = _ScriptedEngine(route: 'emergency');
      await engine.setMode(ChatMode.learn);
      await open(tester, engine);
      await tester.enterText(find.byType(TextField), 'my son was bitten by a snake');
      await tester.pump();
      await tester.tap(find.byTooltip('Send question'));
      await tester.pump();
      await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 100)));
      await tester.pumpAndSettle();
      expect(engine.asked, 1);
      expect(find.text('Open SOS'), findsNWidgets(2), reason: 'the bar and the reply button');
      expect(engine.mode, ChatMode.firstAid);
      expect(
        tester.widget<SegmentedButton<ChatMode>>(find.byType(SegmentedButton<ChatMode>)).selected,
        {ChatMode.firstAid},
      );
    });

    testWidgets('an ordinary answer leaves the mode alone', (tester) async {
      final engine = _ScriptedEngine();
      await engine.setMode(ChatMode.learn);
      await open(tester, engine);
      await tester.enterText(find.byType(TextField), 'how do I keep snakes away');
      await tester.pump();
      await tester.tap(find.byTooltip('Send question'));
      await tester.pump();
      await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 100)));
      await tester.pumpAndSettle();
      expect(engine.mode, ChatMode.learn);
    });
  });
}
