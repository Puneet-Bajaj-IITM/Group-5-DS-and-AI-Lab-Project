import 'dart:async';

/// The language model behind the chat. Messages are `{'role': 'system'|'user'|'assistant', 'content': ...}`.
/// A failure is reported with a [ChatLlmException]; the pipeline then answers with cited source extracts.
abstract class ChatLlm {
  String get name;

  Future<String> chat(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512});

  /// Like [chat], but the answer arrives as it is written. Every event is the whole cleaned answer so far (not
  /// just the new piece), so the last event is the final answer. A failure is a [ChatLlmException] stream error.
  /// Cancelling the subscription stops the generation.
  Stream<String> chatStream(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512});
}

/// Port of `GeneratorError`.
class ChatLlmException implements Exception {
  const ChatLlmException(this.message);
  final String message;

  @override
  String toString() => message;
}

/// Used while no model is installed: every call fails, so questions get the extractive answer.
class NoModelLlm implements ChatLlm {
  const NoModelLlm();

  @override
  String get name => 'none';

  @override
  Future<String> chat(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512}) =>
      Future.error(const ChatLlmException('the chat model is not installed'));

  @override
  Stream<String> chatStream(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512}) =>
      Stream.error(const ChatLlmException('the chat model is not installed'));
}

/// Test double. `replies` are strings or functions of the messages, used in order; then [defaultReply] answers.
class ScriptedLlm implements ChatLlm {
  ScriptedLlm({List<Object> replies = const [], this.defaultReply}) : replies = List.of(replies);

  final List<Object> replies;
  final Object? defaultReply;
  final List<List<Map<String, String>>> calls = [];

  @override
  String get name => 'scripted';

  @override
  Future<String> chat(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512}) async {
    calls.add(messages);
    final reply = replies.isNotEmpty ? replies.removeAt(0) : defaultReply;
    if (reply == null) throw const ChatLlmException('ScriptedLlm has no reply left');
    if (reply is String) return reply;
    return await (reply as FutureOr<String> Function(List<Map<String, String>>))(messages);
  }

  /// Takes the next reply like [chat] and emits it in cumulative pieces (one more word each time).
  @override
  Stream<String> chatStream(List<Map<String, String>> messages, {double temperature = 0.0, int maxTokens = 512}) async* {
    final text = await chat(messages, temperature: temperature, maxTokens: maxTokens);
    final words = text.split(' ');
    for (var i = 1; i <= words.length; i++) {
      yield words.take(i).join(' ');
    }
  }
}
