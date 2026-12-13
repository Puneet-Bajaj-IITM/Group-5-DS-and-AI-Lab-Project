import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_gemma/flutter_gemma.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'llm.dart';

/// Gemma 4 E2B on the phone, through flutter_gemma (LiteRT-LM, `.litertlm`). Everything runs offline.
///
/// How a call maps to the plugin: the model is installed from a file ([FlutterGemma.installModel] with
/// `fromFile`), opened once with [FlutterGemma.getActiveModel], and every [chat] call opens a fresh session whose
/// `systemInstruction` is the system message (the Android LiteRT-LM engine passes it to the model natively).
/// That engine takes ONE user message per session, so earlier turns are folded into it as plain text.
class GemmaLlm implements ChatLlm {
  GemmaLlm({
    required this.modelPath,
    this.contextTokens = 4096,
    this.timeout = const Duration(minutes: 5),
    this._preferences,
  });

  final String modelPath;

  /// The model's context window (prompt and answer together).
  final int contextTokens;

  /// No output for this long and the answer is abandoned (the pipeline then shows source extracts).
  final Duration timeout;

  /// Called while the model loads (can take several seconds the first time).
  void Function()? onLoading;

  /// Called once the model is loaded, with the backend that works ("gpu" or "cpu").
  void Function(String backend)? onLoaded;

  /// Called when a load that [onLoading] announced is over, whether it worked or failed.
  void Function()? onLoadEnd;

  final SharedPreferences? _preferences;
  InferenceModel? _model;
  PreferredBackend _backend = PreferredBackend.gpu;
  Future<void> _queue = Future.value();

  /// True once the model has been loaded and has produced text (a warm-up or a real answer).
  bool _warm = false;

  static const _backendKey = 'chat_llm_backend';
  static bool _initialised = false;

  @override
  String get name => 'gemma-4-E2B-it (${_backend.name})';

  @override
  Future<String> chat(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512}) async {
    var last = '';
    // Nothing is shown before the end, so (unlike [chatStream]) a GPU failure may still be retried on the CPU.
    await for (final text in _open(messages, temperature, maxTokens, streaming: false)) {
      last = text;
    }
    return last;
  }

  /// The answer as it is written: every event is the whole cleaned answer so far, the last one equals
  /// [cleanReply] of everything the model wrote. The generation holds the queue until the stream ends or the
  /// listener cancels (which stops the model and closes the session).
  @override
  Stream<String> chatStream(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512}) =>
      _open(messages, temperature, maxTokens, streaming: true);

  /// With [streaming] false only the final answer is emitted (one event, or none when it is empty).
  Stream<String> _open(
    List<Map<String, String>> messages,
    double temperature,
    int maxTokens, {
    required bool streaming,
  }) {
    final run = _StreamRun();
    late final StreamController<String> controller;
    controller = StreamController<String>(
      onListen: () {
        // One generation at a time: the plugin keeps a single session. The place in the queue is taken when the
        // stream is listened to, so a stream nobody listens to never blocks the next answer.
        final gate = Completer<void>();
        final previous = _queue;
        _queue = gate.future;
        () async {
          try {
            await previous;
            if (!run.cancelled) await _streamOnce(messages, temperature, maxTokens, controller, run, streaming: streaming);
          } catch (error) {
            if (!run.cancelled) controller.addError(ChatLlmException('on-device model failed: $error'));
          } finally {
            gate.complete();
            await controller.close();
          }
        }();
      },
      onCancel: run.cancel,
    );
    return controller.stream;
  }

  /// Loads the model and runs a tiny throwaway generation, so the first real question does not pay for the load
  /// or for preparing the GPU. Goes through the same queue as the answers (a question asked meanwhile waits for
  /// it). Never throws: a failure is only logged, and the question then loads the model itself.
  Future<void> warmUp() {
    final result = _queue.then((_) => _warmUpOnce());
    _queue = result.then<void>((_) {}, onError: (_) {});
    return result;
  }

  Future<void> _warmUpOnce() async {
    if (_warm && _model != null) return;
    final clock = Stopwatch()..start();
    try {
      try {
        await _warmOnce();
      } on ChatLlmException {
        rethrow;
      } catch (error) {
        if (_backend != PreferredBackend.gpu) rethrow;
        // The same rule as an answer: a GPU failure switches to the CPU for good.
        debugPrint('Chat model: GPU failed in warm-up ($error), using the CPU');
        await _remember('cpu');
        await _closeModel();
        _backend = PreferredBackend.cpu;
        await _warmOnce();
      }
      debugPrint('SG_CHAT_WARMUP {"ms": ${clock.elapsedMilliseconds}, "backend": "${_backend.name}"}');
    } catch (error) {
      debugPrint('Chat model: warm-up failed ($error)');
    }
  }

  Future<void> _warmOnce() async {
    final model = await _load();
    final session = await model.createSession(
      temperature: 0.01,
      topK: 1,
      systemInstruction: 'Reply with one short word.',
      enableThinking: false,
    );
    try {
      await session.addQueryChunk(Message.text(text: 'Hi', isUser: true));
      await for (final _ in session.getResponseAsync().timeout(
        timeout,
        onTimeout: (sink) {
          sink.addError(const ChatLlmException('the on-device model took too long'));
          sink.close();
        },
      )) {
        // the first piece shows the model is ready: stop there
        try {
          await session.stopGeneration();
        } catch (_) {}
        break;
      }
    } finally {
      await session.close();
    }
    _warm = true;
    if (_backend == PreferredBackend.gpu) await _remember('gpu');
  }

  /// Frees the model's memory. The next [chat] loads it again.
  Future<void> unload() {
    final done = _queue.then((_) async {
      final model = _model;
      _model = null;
      _warm = false;
      try {
        await model?.close();
      } catch (_) {}
    });
    _queue = done.then<void>((_) {}, onError: (_) {});
    return done;
  }

  Future<void> _streamOnce(
    List<Map<String, String>> messages,
    double temperature,
    int maxTokens,
    StreamController<String> out,
    _StreamRun run, {
    required bool streaming,
  }) async {
    var lastSent = '';
    var shownText = false;
    var buffered = '';
    void emit(String snapshot) {
      if (run.cancelled) return;
      if (!streaming) {
        buffered = snapshot;
        return;
      }
      if (snapshot == lastSent) return;
      lastSent = snapshot;
      if (snapshot.isNotEmpty) shownText = true;
      out.add(snapshot);
    }

    try {
      try {
        await _generate(messages, temperature, maxTokens, emit, run, streaming: streaming);
      } on ChatLlmException {
        rethrow;
      } catch (error) {
        if (_backend != PreferredBackend.gpu || run.cancelled) rethrow;
        // The GPU path failed on this phone: remember it, and run on the CPU from now on.
        debugPrint('Chat model: GPU failed ($error), using the CPU');
        await _remember('cpu');
        await _closeModel();
        _backend = PreferredBackend.cpu;
        // Text already on screen cannot be taken back: show the error (the next answer runs on the CPU).
        if (shownText) rethrow;
        buffered = '';
        lastSent = '';
        await _generate(messages, temperature, maxTokens, emit, run, streaming: streaming);
      }
      if (!streaming && !run.cancelled && buffered.isNotEmpty) out.add(buffered);
    } on ChatLlmException catch (error) {
      if (!run.cancelled) out.addError(error);
    } catch (error) {
      if (!run.cancelled) out.addError(ChatLlmException('on-device model failed: $error'));
    }
  }

  Future<void> _closeModel() async {
    final model = _model;
    _model = null;
    _warm = false;
    try {
      await model?.close();
    } catch (_) {}
  }

  Future<SharedPreferences?> _prefs() async {
    try {
      return _preferences ?? await SharedPreferences.getInstance();
    } catch (_) {
      return null;
    }
  }

  Future<void> _remember(String value) async => (await _prefs())?.setString(_backendKey, value);

  Future<InferenceModel> _load() async {
    final loaded = _model;
    if (loaded != null) return loaded;
    onLoading?.call();
    try {
      return await _loadModel();
    } finally {
      onLoadEnd?.call();
    }
  }

  Future<InferenceModel> _loadModel() async {
    if (!_initialised) {
      await FlutterGemma.initialize();
      _initialised = true;
    }
    final stored = (await _prefs())?.getString(_backendKey);
    // "gpu_trying" means the app was killed while the GPU path was starting: treat that as a GPU failure.
    if (stored == 'cpu' || stored == 'gpu_trying') {
      _backend = PreferredBackend.cpu;
      if (stored == 'gpu_trying') await _remember('cpu');
    }
    await FlutterGemma.installModel(
      modelType: ModelType.gemmaIt,
      fileType: ModelFileType.litertlm,
    ).fromFile(modelPath).install();
    if (_backend == PreferredBackend.gpu && stored != 'gpu') await _remember('gpu_trying');
    final model = await FlutterGemma.getActiveModel(maxTokens: contextTokens, preferredBackend: _backend);
    _model = model;
    onLoaded?.call(_backend.name);
    return model;
  }

  Future<void> _generate(
    List<Map<String, String>> messages,
    double temperature,
    int maxTokens,
    void Function(String snapshot) emit,
    _StreamRun run, {
    required bool streaming,
  }) async {
    final model = await _load();
    if (run.cancelled) return;
    final system = [for (final m in messages) if (m['role'] == 'system') m['content']!].join('\n\n');
    final user = _userText(messages);
    // Greedy decoding (topK 1); the sampler is given the lowest temperature the plugin accepts as non-zero.
    final session = await model.createSession(
      temperature: temperature <= 0 ? 0.01 : temperature,
      topK: 1,
      systemInstruction: system.isEmpty ? null : system,
      enableThinking: false,
    );
    final answer = StringBuffer();
    final charBudget = maxTokens * 4; // about 4 characters a token
    var finished = false;
    var overBudget = false;
    StreamSubscription<String>? subscription;
    try {
      if (!run.cancelled) {
        await session.addQueryChunk(Message.text(text: user, isUser: true));
      }
      if (!run.cancelled) {
        final done = Completer<void>();
        run.wake = () {
          if (!done.isCompleted) done.complete();
        };
        subscription = session
            .getResponseAsync()
            .timeout(
              timeout,
              onTimeout: (sink) {
                sink.addError(const ChatLlmException('the on-device model took too long'));
                sink.close();
              },
            )
            .listen(
              (piece) {
                if (run.cancelled || done.isCompleted) return;
                answer.write(piece);
                if (streaming) emit(cleanPartial(answer.toString()));
                if (answer.length >= charBudget) {
                  overBudget = true;
                  done.complete();
                }
              },
              onError: (Object error, StackTrace stack) {
                if (!done.isCompleted) done.completeError(error, stack);
              },
              onDone: () {
                if (!done.isCompleted) done.complete();
              },
              cancelOnError: true,
            );
        await done.future;
        finished = !run.cancelled;
      }
    } finally {
      run.wake = null;
      // Stop the model first (awaited, so it cannot race the close below), and only then close the session.
      if (overBudget || run.cancelled) {
        try {
          await session.stopGeneration();
        } catch (_) {}
      }
      await subscription?.cancel();
      await session.close();
    }
    if (!finished) return;
    _warm = true;
    if (_backend == PreferredBackend.gpu) await _remember('gpu');
    emit(streaming ? cleanPartial(answer.toString(), finished: true) : cleanReply(answer.toString()));
  }

  /// The user turn: earlier turns as plain text, then the last user message.
  static String _userText(List<Map<String, String>> messages) {
    final turns = [for (final m in messages) if (m['role'] != 'system') m];
    if (turns.length <= 1) return turns.isEmpty ? '' : turns.single['content']!;
    final earlier = StringBuffer('Earlier in this conversation:\n');
    for (final turn in turns.take(turns.length - 1)) {
      earlier.writeln('${turn['role'] == 'assistant' ? 'Assistant' : 'User'}: ${turn['content']}');
    }
    return '$earlier\n${turns.last['content']}';
  }

  static final _think = RegExp(r'<think>.*?</think>', dotAll: true, caseSensitive: false);
  static final _channel = RegExp(r'<\|channel>thought\r?\n.*?<channel\|>', dotAll: true);
  static final _openThink = RegExp(r'<think>', caseSensitive: false);
  static const _openChannel = '<|channel>thought';

  /// Removes reasoning blocks the way the Python generator does, plus Gemma 4's own thought channel.
  @visibleForTesting
  static String cleanReply(String text) => text.replaceAll(_think, '').replaceAll(_channel, '').trim();

  /// [cleanReply] for text that is still being written: everything from a thought block that has opened and not
  /// closed yet is cut as well (and an opening tag that has only just started to arrive), so half-finished
  /// reasoning never shows on screen. With [finished] the text is complete, so a trailing `<` is kept as written
  /// (a thought block that never closed is still cut).
  @visibleForTesting
  static String cleanPartial(String text, {bool finished = false}) {
    var out = text.replaceAll(_think, '').replaceAll(_channel, '');
    final cuts = [out.indexOf(_openThink), out.indexOf(_openChannel)].where((i) => i >= 0);
    if (cuts.isNotEmpty) {
      out = out.substring(0, cuts.reduce((a, b) => a < b ? a : b));
    } else if (!finished) {
      final lt = out.lastIndexOf('<');
      if (lt >= 0) {
        final tail = out.substring(lt).toLowerCase();
        if ('<think>'.startsWith(tail) || _openChannel.startsWith(tail)) out = out.substring(0, lt);
      }
    }
    return out.trim();
  }
}

/// The state of one streamed generation, shared between the stream and the code that runs it.
class _StreamRun {
  bool cancelled = false;

  /// Wakes the generation loop so it can stop without waiting for the next piece.
  void Function()? wake;

  /// The listener went away. The generation loop does the stopping itself (it stops the model and closes the
  /// session in order, and only then lets the next generation start).
  void cancel() {
    if (cancelled) return;
    cancelled = true;
    wake?.call();
  }
}
