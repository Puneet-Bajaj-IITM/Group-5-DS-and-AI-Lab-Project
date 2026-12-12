import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;

import '../models/chat.dart';
import 'gemma_llm.dart';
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
    await models.refresh();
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
          notifyListeners();
        };
        llm.onLoaded = (_) {
          modelLoading = false;
          if (_stageText != null) _onStatus?.call(_stageText!);
          notifyListeners();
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
  }) async {
    _pipeline ??= _pipelineLoader(const NoModelLlm());
    onStatus?.call('Starting…');
    await models.refresh();
    final pipeline = await _pipeline!;
    pipeline.llm = _currentLlm();
    _onStatus = onStatus;
    try {
      final response = await pipeline.answer(
        question,
        history: history,
        identification: identification,
        fastEmergency: true,
        onStage: (stage) {
          _stageText = switch (stage) {
            ChatStage.understanding => 'Reading your question…',
            ChatStage.searching => 'Searching guidance…',
            ChatStage.writing => pipeline.llm is NoModelLlm ? 'Finding sources…' : 'Writing answer…',
          };
          onStatus?.call(_stageText!);
        },
      );
      return ChatReply(
        answer: response.answer,
        route: response.route,
        citations: response.citations,
        cards: response.cards,
        fallbackUsed: response.fallbackUsed,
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
    models.removeListener(notifyListeners);
    super.dispose();
  }
}
