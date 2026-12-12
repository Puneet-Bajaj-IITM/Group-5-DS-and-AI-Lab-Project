import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:serpentguard/chat/chat_engine.dart';
import 'package:serpentguard/chat/gemma_llm.dart';
import 'package:serpentguard/chat/model_manager.dart';
import 'package:serpentguard/models/last_capture.dart';
import 'package:serpentguard/models/verdict.dart';
import 'package:serpentguard/services/classifier.dart';
import 'package:serpentguard/services/store.dart';
import 'package:serpentguard/state/app_state.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'helpers.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('The model reply is cleaned of reasoning blocks', () {
    expect(GemmaLlm.cleanReply('<think>hmm</think>\n The answer. [1] '), 'The answer. [1]');
    expect(GemmaLlm.cleanReply('<|channel>thought\nplan<channel|>Keep calm. [2]'), 'Keep calm. [2]');
    expect(GemmaLlm.cleanReply('Plain.'), 'Plain.');
  });

  group('last capture', () {
    late AppState state;
    setUp(() async {
      SharedPreferences.setMockInitialValues({});
      final catalog = loadCatalog();
      state = AppState(catalog: catalog, classifier: DemoClassifier(catalog, loadRules()), store: await Store.open());
    });

    test('is remembered, saved and restored', () async {
      final demo = (state.classifier as DemoClassifier).forSpecies(0);
      await state.rememberCapture(demo, source: CaptureSource.video);
      final capture = state.lastCapture!;
      expect(capture.source, CaptureSource.video);
      expect(capture.speciesId, demo.top.first.species.id);
      expect(capture.toIdentification()['species_id'], capture.speciesId);
      final saved = LastCapture.tryParse(jsonDecode(jsonEncode((await Store.open()).readMap('last_capture'))) as Map<String, dynamic>?);
      expect(saved?.speciesId, capture.speciesId);
      expect(saved?.verdict, capture.verdict);
      expect(saved?.source, CaptureSource.video);
    });

    test('a "no snake" result is not a capture', () async {
      const none = Identification(verdict: Verdict.notListed, reason: '', top: [], isDemo: false, snakeFound: false);
      await state.rememberCapture(none, source: CaptureSource.photo);
      expect(state.lastCapture, isNull);
      expect(LastCapture.from(none, source: CaptureSource.photo), isNull);
    });

    test('an unreadable saved record is no capture', () {
      expect(LastCapture.tryParse({'time': 'x'}), isNull);
      expect(LastCapture.tryParse(null), isNull);
    });

    test('saved results without a percentage keep no confidence', () {
      final id = Identification(
        verdict: Verdict.unknown,
        reason: '',
        top: [SpeciesScore(loadCatalog().all.first, double.nan)],
        isDemo: false,
      );
      final capture = LastCapture.from(id, source: CaptureSource.photo)!;
      expect(capture.confidence, isNull);
      expect(jsonEncode(capture.toJson()), isNotEmpty);
    });
  });

  group('engine with the real knowledge pack', () {
    late ChatEngine engine;
    setUp(() => engine = ChatEngine(models: ChatModelManager(searchDirs: () async => [], downloadDir: () async => throw StateError('no'))));

    test('answers from the sources without a model, using the isolate and the bundled assets', () async {
      await engine.prepare();
      expect(engine.models.ready, isFalse);
      expect(engine.modeLine, 'Offline quick answers (model not installed)');
      final stages = <String>[];
      final reply = await engine.answer(
        'How can I avoid snakes around my house at night?',
        onStatus: stages.add,
      );
      expect(reply.fallbackUsed, isTrue);
      expect(reply.answer, isNotEmpty);
      expect(reply.citations, isNotEmpty);
      expect(stages, containsAll(['Reading your question…', 'Searching guidance…', 'Finding sources…']));
    });

    test('an emergency returns the cards with no model call', () async {
      final reply = await engine.answer('My son was just bitten by a cobra');
      expect(reply.route, 'emergency');
      expect(reply.cards, isNotEmpty);
    });

    test('the last capture shapes a question about "this snake"', () async {
      final reply = await engine.answer(
        'Where does this snake live?',
        identification: {'species_id': 29, 'confidence': 0.9, 'is_demo': false},
      );
      expect(reply.answer, isNotEmpty);
    });
  });
}
