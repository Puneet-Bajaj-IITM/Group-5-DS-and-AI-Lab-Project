// Loading the chat model ahead of the first question.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:serpentguard/chat/chat_engine.dart';
import 'package:serpentguard/chat/gemma_llm.dart';
import 'package:serpentguard/chat/knowledge.dart';
import 'package:serpentguard/chat/llm.dart';
import 'package:serpentguard/chat/model_manager.dart';
import 'package:serpentguard/chat/pipeline.dart';
import 'package:serpentguard/chat/species.dart';

/// A GemmaLlm that never touches the plugin. Like the real one, a question waits for a warm-up in progress.
class _FakeGemma extends GemmaLlm {
  _FakeGemma(String path) : super(modelPath: path);

  final events = <String>[];
  final release = Completer<void>();
  Future<void> _gate = Future.value();
  bool loadFails = false;
  String reply = 'Keep a safe distance [1].';

  @override
  Future<void> warmUp() {
    events.add('warm-start');
    onLoading?.call();
    if (loadFails) {
      // the load failed: the model tells the engine it is over, but never that it is loaded
      onLoadEnd?.call();
      return Future.value();
    }
    final done = release.future.then((_) {
      events.add('warm-end');
      onLoaded?.call('cpu');
      onLoadEnd?.call();
    });
    _gate = done;
    return done;
  }

  @override
  Stream<String> chatStream(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512}) async* {
    await _gate;
    events.add('chat');
    yield reply;
  }
}

void main() {
  late Directory dir;
  late KnowledgePack pack;
  late SpeciesLinker linker;

  setUpAll(() {
    pack = KnowledgePack.parse(File('assets/chat/knowledge.json').readAsStringSync());
    final species = (jsonDecode(File('assets/species.json').readAsStringSync()) as List).cast<Map<String, dynamic>>();
    linker = SpeciesLinker(species, pack.aliases);
  });
  setUp(() {
    SharedPreferences.setMockInitialValues({});
    dir = Directory.systemTemp.createTempSync('warmup');
  });
  tearDown(() => dir.deleteSync(recursive: true));

  ChatModelManager models({bool installed = true}) {
    if (installed) File('${dir.path}/m.bin').writeAsBytesSync(List.filled(10, 1));
    return ChatModelManager(
      fileName: 'm.bin',
      expectedBytes: 10,
      sha256Hex: null,
      searchDirs: () async => [dir],
      downloadDir: () async => dir,
    );
  }

  test('warmUp does nothing without a model', () async {
    final made = <_FakeGemma>[];
    final engine = ChatEngine(
      models: models(installed: false),
      pipelineLoader: (llm) async => ChatPipeline(pack, linker, llm),
      llmFactory: (path) => _FakeGemma(path)..also(made.add),
    );
    await engine.prepare();
    await engine.warmUp();
    expect(made, isEmpty);
  });

  test('warmUp does nothing when the model is not a Gemma one', () async {
    var asked = 0;
    final engine = ChatEngine(
      models: models(),
      pipelineLoader: (llm) async => ChatPipeline(pack, linker, llm),
      llmFactory: (path) {
        asked++;
        return ScriptedLlm();
      },
    );
    await engine.prepare();
    await engine.warmUp();
    expect(asked, 1); // the model was looked at, and there was nothing to warm
  });

  test('the timing line says how many passages were sent and whether the answer was a refusal', () async {
    Future<Map<String, dynamic>> logged(String reply) async {
      final lines = <String>[];
      final old = debugPrint;
      debugPrint = (message, {wrapWidth}) => lines.add(message ?? '');
      addTearDown(() => debugPrint = old);
      final engine = ChatEngine(
        models: models(),
        pipelineLoader: (llm) async => ChatPipeline(pack, linker, llm),
        llmFactory: (path) => _FakeGemma(path)..reply = reply,
      );
      await engine.prepare();
      await engine.answer('how to prevent krait bites at night');
      final line = lines.singleWhere((l) => l.startsWith('SG_CHAT_TIMING '));
      return jsonDecode(line.substring('SG_CHAT_TIMING '.length)) as Map<String, dynamic>;
    }

    final normal = await logged('Keep a safe distance [1].');
    expect(normal['refused'], isFalse);
    expect(normal['k'], 8);
    final refused = await logged("I don't have reliable information on that.");
    expect(refused['refused'], isTrue);
  });

  test('a failed load does not leave "Loading the chat model…" on', () async {
    final made = <_FakeGemma>[];
    final engine = ChatEngine(
      models: models(),
      pipelineLoader: (llm) async => ChatPipeline(pack, linker, llm),
      llmFactory: (path) => _FakeGemma(path)..also(made.add)..loadFails = true,
    );
    await engine.prepare();
    await engine.warmUp();
    expect(engine.modelLoading, isFalse);
    made.single.release.complete();
    final status = <String>[];
    await engine.answer('how to prevent krait bites at night', onStatus: status.add);
    expect(status, isNot(contains('Loading the chat model…')));
  });

  test('changing the safety check after the engine is disposed is harmless', () async {
    final engine = ChatEngine(models: models(installed: false));
    engine.dispose();
    await engine.setSafetyCheck(true);
    expect(engine.safetyCheck, isTrue);
  });

  test('warmUp loads the model once; a question asked meanwhile waits for it and says so', () async {
    final made = <_FakeGemma>[];
    final engine = ChatEngine(
      models: models(),
      pipelineLoader: (llm) async => ChatPipeline(pack, linker, llm),
      llmFactory: (path) => _FakeGemma(path)..also(made.add),
    );
    await engine.prepare();
    final warm = engine.warmUp();
    final status = <String>[];
    final reply = engine.answer('how to prevent krait bites at night', onStatus: status.add);
    await Future<void>.delayed(const Duration(milliseconds: 50));
    expect(made.single.events, ['warm-start']); // the question has not been answered yet
    expect(engine.modelLoading, isTrue);
    made.single.release.complete();
    await warm;
    final answer = await reply;
    expect(made, hasLength(1));
    expect(made.single.events, ['warm-start', 'warm-end', 'chat']);
    expect(status, contains('Loading the chat model…'));
    expect(answer.answer, 'Keep a safe distance [1].');
    expect(engine.modelLoading, isFalse);
  });
}

extension<T> on T {
  void also(void Function(T) block) => block(this);
}
