import 'last_capture.dart';

class ChatReply {
  const ChatReply({
    required this.answer,
    required this.route,
    this.citations = const [],
    this.cards = const [],
    this.fallbackUsed = false,
    this.checked = true,
  });

  final String answer;
  final String route;
  final List<Map<String, dynamic>> citations;
  final List<Map<String, dynamic>> cards;
  final bool fallbackUsed;

  /// False when the answer was shown as the model wrote it, without the safety check. Kept for the record.
  final bool checked;

  factory ChatReply.fromJson(Map<String, dynamic> json) => ChatReply(
    answer: json['answer'] as String,
    route: json['route'] as String,
    citations: (json['citations'] as List? ?? []).cast<Map<String, dynamic>>(),
    cards: (json['cards'] as List? ?? []).cast<Map<String, dynamic>>(),
    fallbackUsed: json['fallback_used'] as bool? ?? false,
    checked: json['checked'] as bool? ?? true,
  );

  Map<String, dynamic> toJson() => {
    'answer': answer,
    'route': route,
    'citations': citations,
    'cards': cards,
    'fallback_used': fallbackUsed,
    'checked': checked,
  };
}

class ChatTurn {
  ChatTurn({
    String? id,
    required this.question,
    this.identification,
    this.history = const [],
    this.reply,
    this.error,
  }) : id = id ?? DateTime.now().microsecondsSinceEpoch.toString();

  final String id;
  final String question;
  final Map<String, dynamic>? identification;
  final List<Map<String, dynamic>> history;
  ChatReply? reply;
  String? error;
  bool sending = false;

  /// What the chat is doing right now ("Searching guidance…"). Not saved.
  String? stage;

  /// The answer so far while it is being written (no safety check). Not saved.
  String? partial;

  Map<String, dynamic> toJson() => {
    'id': id,
    'question': question,
    'identification': identification,
    'history': history,
    'reply': reply?.toJson(),
    'error': error,
  };

  factory ChatTurn.fromJson(Map<String, dynamic> json) {
    final reply = json['reply'] as Map<String, dynamic>?;
    return ChatTurn(
      id: json['id'] as String,
      question: json['question'] as String,
      identification: json['identification'] as Map<String, dynamic>?,
      history: (json['history'] as List? ?? []).cast<Map<String, dynamic>>(),
      reply: reply == null ? null : ChatReply.fromJson(reply),
      error: reply == null
          ? json['error'] as String? ??
                'This question has no saved answer. Tap Retry to send it.'
          : null,
    );
  }
}

class ChatConversation {
  ChatConversation({
    String? id,
    this.context,
    this.identification,
    this.capture,
    List<ChatTurn>? messages,
    DateTime? updated,
  }) : id = id ?? DateTime.now().microsecondsSinceEpoch.toString(),
       messages = messages ?? [],
       updated = updated ?? DateTime.now();

  final String id;
  String? context;
  Map<String, dynamic>? identification;

  /// The snake this conversation is about (null when the user removed it or there was none).
  LastCapture? capture;
  final List<ChatTurn> messages;
  DateTime updated;
  bool deleted = false;
  bool get sending => messages.any((turn) => turn.sending);

  List<Map<String, dynamic>> recentHistory() => [
    for (final turn in messages.where((turn) => turn.reply != null)) ...[
      {'role': 'user', 'content': _excerpt(turn.question)},
      if (turn.reply!.answer.isNotEmpty)
        {'role': 'assistant', 'content': _excerpt(turn.reply!.answer)},
    ],
  ].reversed.take(4).toList().reversed.toList();

  static String _excerpt(String value) =>
      value.length > 800 ? value.substring(0, 800) : value;

  Map<String, dynamic> toJson() => {
    'id': id,
    'context': context,
    'identification': identification,
    'capture': capture?.toJson(),
    'messages': messages.map((turn) => turn.toJson()).toList(),
    'updated': updated.toIso8601String(),
  };

  factory ChatConversation.fromJson(
    Map<String, dynamic> json,
  ) => ChatConversation(
    id: json['id'] as String,
    context: json['context'] as String?,
    identification: json['identification'] as Map<String, dynamic>?,
    capture: LastCapture.tryParse(json['capture'] as Map<String, dynamic>?),
    messages: (json['messages'] as List)
        .map(
          (item) => item is String
              ? ChatTurn(
                  question: item,
                  error:
                      'Saved before chat was connected. Tap Retry to send it.',
                )
              : ChatTurn.fromJson(item as Map<String, dynamic>),
        )
        .toList(),
    updated: DateTime.parse(json['updated'] as String),
  );
}
