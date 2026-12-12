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

  final SharedPreferences? _preferences;
  InferenceModel? _model;
  PreferredBackend _backend = PreferredBackend.gpu;
  Future<void> _queue = Future.value();

  static const _backendKey = 'chat_llm_backend';
  static bool _initialised = false;

  @override
  String get name => 'gemma-4-E2B-it (${_backend.name})';

  @override
  Future<String> chat(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512}) {
    // One generation at a time: the plugin keeps a single session.
    final result = _queue.then((_) => _chatOnce(messages, temperature, maxTokens));
    _queue = result.then<void>((_) {}, onError: (_) {});
    return result;
  }

  /// Frees the model's memory. The next [chat] loads it again.
  Future<void> unload() {
    final done = _queue.then((_) async {
      final model = _model;
      _model = null;
      try {
        await model?.close();
      } catch (_) {}
    });
    _queue = done.then<void>((_) {}, onError: (_) {});
    return done;
  }

  Future<String> _chatOnce(List<Map<String, String>> messages, double temperature, int maxTokens) async {
    try {
      try {
        return await _generate(messages, temperature, maxTokens);
      } on ChatLlmException {
        rethrow;
      } catch (error) {
        if (_backend != PreferredBackend.gpu) rethrow;
        // The GPU path failed on this phone: remember it, and run on the CPU from now on.
        debugPrint('Chat model: GPU failed ($error), using the CPU');
        await _remember('cpu');
        await _closeModel();
        _backend = PreferredBackend.cpu;
        return await _generate(messages, temperature, maxTokens);
      }
    } on ChatLlmException {
      rethrow;
    } catch (error) {
      throw ChatLlmException('on-device model failed: $error');
    }
  }

  Future<void> _closeModel() async {
    final model = _model;
    _model = null;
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

  Future<String> _generate(List<Map<String, String>> messages, double temperature, int maxTokens) async {
    final model = await _load();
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
    try {
      await session.addQueryChunk(Message.text(text: user, isUser: true));
      await for (final piece in session.getResponseAsync().timeout(
        timeout,
        onTimeout: (sink) {
          sink.addError(const ChatLlmException('the on-device model took too long'));
          sink.close();
        },
      )) {
        answer.write(piece);
        if (answer.length >= charBudget) {
          try {
            await session.stopGeneration();
          } catch (_) {}
          break;
        }
      }
    } finally {
      await session.close();
    }
    if (_backend == PreferredBackend.gpu) await _remember('gpu');
    return cleanReply(answer.toString());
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
  static final _channel = RegExp(r'<\|channel>thought\n.*?<channel\|>', dotAll: true);

  /// Removes reasoning blocks the way the Python generator does, plus Gemma 4's own thought channel.
  @visibleForTesting
  static String cleanReply(String text) => text.replaceAll(_think, '').replaceAll(_channel, '').trim();
}
