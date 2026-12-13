import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:shared_preferences/shared_preferences.dart';

import '../models/chat.dart';
import 'chat_mode.dart';
import 'gemma_llm.dart';
import 'guardrails.dart';
import 'knowledge.dart';
import 'llm.dart';
import 'model_manager.dart';
import 'pipeline.dart';
import 'species.dart';

/// Everything the chat screen needs: the knowledge pack (loaded once, off the UI thread), the on-device model and
/// its installer, and the pipeline that answers a question. Nothing here uses the network except the one-time
/// model download.
class ChatEngine extends ChangeNotifier {
  ChatEngine({ChatModelManager? models, Future<ChatPipeline> Function(ChatLlm llm)? pipelineLoader, this._llmFactory})
    : models = models ?? ChatModelManager(),
      _pipelineLoader = pipelineLoader ?? _loadPipeline {
    this.models.addListener(notifyListeners);
  }

  /// The one engine the app uses.
  static final ChatEngine shared = ChatEngine();

  final ChatModelManager models;
  final Future<ChatPipeline> Function(ChatLlm llm) _pipelineLoader;
  final ChatLlm Function(String path)? _llmFactory;
  Future<ChatPipeline>? _pipeline;
  ChatLlm? _llm;
  String? _llmPath;
  void Function(String)? _onStatus;
  String? _stageText;

  static const safetyCheckKey = 'chat.safety_check';

  /// When on, each answer is written in full, checked against the sources and only then shown. When off (the
  /// default) answers appear as the model writes them. Saved on the phone.
  bool safetyCheck = false;
  static const modeKey = 'chat.mode';

  /// What the chat is for: any question, first aid, or learning about snakes. Saved on the phone.
  ChatMode mode = ChatMode.ask;
  Future<void>? _settings;
  bool _disposed = false;

  /// Reads the saved settings (once). Safe to call many times; never throws.
  Future<void> loadSettings() => _settings ??= _readSettings();

  Future<void> _readSettings() async {
    try {
      final prefs = await SharedPreferences.getInstance();
      final saved = prefs.getBool(safetyCheckKey) ?? false;
      final savedMode = ChatMode.fromKey(prefs.getString(modeKey));
      if ((saved != safetyCheck || savedMode != mode) && !_disposed) {
        safetyCheck = saved;
        mode = savedMode;
        notifyListeners();
      }
    } catch (_) {}
  }

  Future<void> setSafetyCheck(bool on) async {
    // A value read late must not overwrite this choice.
    await loadSettings();
    safetyCheck = on;
    if (!_disposed) notifyListeners();
    try {
      await (await SharedPreferences.getInstance()).setBool(safetyCheckKey, on);
    } catch (_) {}
  }

  Future<void> setMode(ChatMode next) async {
    // A value read late must not overwrite this choice.
    await loadSettings();
    mode = next;
    if (!_disposed) notifyListeners();
    try {
      await (await SharedPreferences.getInstance()).setString(modeKey, next.key);
    } catch (_) {}
  }

  /// True while the model file is being loaded into memory (the first answer after opening the chat).
  bool modelLoading = false;

  static Future<ChatPipeline> _loadPipeline(ChatLlm llm) async {
    final source = await rootBundle.loadString('assets/chat/knowledge.json');
    final pack = await compute(KnowledgePack.parse, source);
    final rows = (jsonDecode(await rootBundle.loadString('assets/species.json')) as List).cast<Map<String, dynamic>>();
    return ChatPipeline(pack, SpeciesLinker(rows, pack.aliases), llm);
  }

  /// A line for the chat screen about what answers it can give right now.
  String get modeLine => models.ready
      ? 'Answers are written on this phone, offline.'
      : 'Offline quick answers (model not installed)';

  /// Starts loading the pack and looks for the model. Safe to call many times.
  Future<void> prepare() async {
    _pipeline ??= _pipelineLoader(const NoModelLlm());
    unawaited(loadSettings());
    await models.refresh();
  }

  /// Loads the chat model ahead of the first question (it takes ~15 s) and runs one tiny generation so the GPU
  /// is ready too. Does nothing when the model is not installed. Never throws. A question asked meanwhile waits
  /// for it and shows "Loading the chat model…".
  Future<void> warmUp() async {
    try {
      if (!models.ready) return;
      final llm = _currentLlm();
      if (llm is GemmaLlm) await llm.warmUp();
    } catch (error) {
      debugPrint('Chat model: warm-up failed ($error)');
    }
  }

  ChatLlm _currentLlm() {
    final path = models.ready ? models.path : null;
    if (path == null) {
      _llm = null;
      _llmPath = null;
      return const NoModelLlm();
    }
    if (_llm == null || _llmPath != path) {
      final made = _llmFactory?.call(path);
      final llm = made ?? GemmaLlm(modelPath: path);
      if (llm is GemmaLlm) {
        llm.onLoading = () {
          modelLoading = true;
          _onStatus?.call('Loading the chat model…');
          if (!_disposed) notifyListeners();
        };
        llm.onLoaded = (_) {
          modelLoading = false;
          if (_stageText != null) _onStatus?.call(_stageText!);
          if (!_disposed) notifyListeners();
        };
        // Also runs when the load failed, so "Loading the chat model…" cannot stay on for good.
        llm.onLoadEnd = () {
          if (!modelLoading) return;
          modelLoading = false;
          if (!_disposed) notifyListeners();
        };
      }
      _llm = llm;
      _llmPath = path;
    }
    return _llm!;
  }

  /// Answers [question]. [identification] is the last captured snake ({species_id, confidence, is_demo}).
  /// [onStatus] receives short progress text for the screen.
  Future<ChatReply> answer(
    String question, {
    List<Map<String, dynamic>> history = const [],
    Map<String, dynamic>? identification,
    void Function(String status)? onStatus,
    void Function(String partial)? onPartial,
  }) async {
    _pipeline ??= _pipelineLoader(const NoModelLlm());
    onStatus?.call('Starting…');
    await loadSettings();
    await models.refresh();
    final pipeline = await _pipeline!;
    pipeline.llm = _currentLlm();
    _onStatus = onStatus;
    final clock = Stopwatch()..start();
    try {
      final response = await pipeline.answer(
        question,
        history: history,
        identification: identification,
        fastEmergency: true,
        check: safetyCheck,
        mode: mode,
        onPartial: onPartial,
        onStage: (stage) {
          _stageText = switch (stage) {
            ChatStage.understanding => 'Reading your question…',
            ChatStage.searching => 'Searching guidance…',
            ChatStage.writing => pipeline.llm is NoModelLlm ? 'Finding sources…' : 'Writing answer…',
          };
          onStatus?.call(modelLoading ? 'Loading the chat model…' : _stageText!);
        },
      );
      debugPrint(
        'SG_CHAT_TIMING ${jsonEncode({
          'checked': safetyCheck,
          'mode': mode.key,
          'route': response.route,
          'fallback': response.fallbackUsed,
          'llm': pipeline.llm.name,
          'chars': response.answer.length,
          'refused': isRefusal(response.answer),
          'k': response.passagesSent,
          'total': clock.elapsedMilliseconds,
          ...response.timingsMs,
        })}',
      );
      return ChatReply(
        answer: response.answer,
        route: response.route,
        citations: response.citations,
        cards: response.cards,
        fallbackUsed: response.fallbackUsed,
        checked: response.guardrail['checked'] != false,
      );
    } finally {
      _onStatus = null;
      _stageText = null;
    }
  }

  /// Frees the model's memory (the chat screen closed). The next answer loads it again.
  Future<void> unloadModel() async {
    final llm = _llm;
    modelLoading = false;
    if (llm is GemmaLlm) await llm.unload();
  }

  @override
  void dispose() {
    _disposed = true;
    models.removeListener(notifyListeners);
    super.dispose();
  }
}
