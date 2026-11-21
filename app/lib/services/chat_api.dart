import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

import '../models/chat.dart';

class ChatApiError implements Exception {
  const ChatApiError(this.message);
  final String message;
  @override
  String toString() => message;
}

class ChatApi {
  ChatApi({String? server, http.Client? client})
    : base = Uri.parse(
        server ??
            const String.fromEnvironment(
              'CHAT_API_URL',
              defaultValue: 'http://127.0.0.1:8081',
            ),
      ),
      _client = client ?? http.Client();

  final Uri base;
  final http.Client _client;

  Future<ChatReply> send(String conversationId, ChatTurn turn) async {
    if (!base.hasAuthority ||
        base.userInfo.isNotEmpty ||
        base.hasQuery ||
        base.hasFragment ||
        (base.path.isNotEmpty && base.path != '/') ||
        !['http', 'https'].contains(base.scheme) ||
        (kReleaseMode && base.scheme != 'https')) {
      throw const ChatApiError(
        'The chat server address is invalid. Release builds require HTTPS.',
      );
    }
    try {
      final response = await _client
          .post(
            base.resolve('/chat'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'conversation_id': conversationId,
              'message_id': turn.id,
              'question': turn.question,
              'history': turn.history,
              'identification': turn.identification,
            }),
          )
          .timeout(const Duration(seconds: 100));
      if (response.statusCode != 200) {
        throw ChatApiError(switch (response.statusCode) {
          400 ||
          413 => 'The question could not be sent. Try a shorter message.',
          429 || 503 =>
            'Chat is busy or temporarily unavailable. Please retry shortly.',
          _ =>
            'The chat server returned an error (${response.statusCode}). Please retry.',
        });
      }
      final json =
          jsonDecode(utf8.decode(response.bodyBytes)) as Map<String, dynamic>;
      if (json['conversation_id'] != conversationId ||
          json['message_id'] != turn.id) {
        throw const FormatException('Response IDs do not match.');
      }
      final reply = ChatReply.fromJson(json);
      if (reply.answer.trim().isEmpty && reply.cards.isEmpty) {
        throw const FormatException('Response is empty.');
      }
      return reply;
    } on TimeoutException {
      throw const ChatApiError(
        'The reply took too long. Your question is saved. Tap Retry.',
      );
    } on SocketException {
      throw const ChatApiError(
        'Cannot reach chat. Check your connection and try again.',
      );
    } on http.ClientException {
      throw const ChatApiError(
        'Cannot reach chat. Check your connection and try again.',
      );
    } on FormatException {
      throw const ChatApiError(
        'The chat server sent an unreadable reply. Please retry.',
      );
    } on TypeError {
      throw const ChatApiError(
        'The chat server sent an unreadable reply. Please retry.',
      );
    }
  }

  void close() => _client.close();
}
