import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';
import 'package:serpentguard/app.dart';
import 'package:serpentguard/models/chat.dart';
import 'package:serpentguard/screens/chat_screen.dart';
import 'package:serpentguard/services/chat_api.dart';
import 'package:shared_preferences/shared_preferences.dart';

http.Response answer(
  http.Request request, {
  String text = 'Source-backed answer. [1]',
}) {
  final body = jsonDecode(request.body) as Map<String, dynamic>;
  return http.Response(
    jsonEncode({
      'conversation_id': body['conversation_id'],
      'message_id': body['message_id'],
      'answer': text,
      'route': 'rag',
      'citations': [
        {
          'n': 1,
          'source_name': 'Test guideline',
          'url': 'https://example.org',
          'page': 1,
        },
      ],
      'cards': [],
      'fallback_used': false,
    }),
    200,
  );
}

void main() {
  setUp(() => SharedPreferences.setMockInitialValues({}));

  test(
    'Legacy questions survive migration and interrupted requests can retry',
    () {
      final conversation = ChatConversation.fromJson({
        'id': 'old',
        'context': 'Common krait',
        'messages': ['Old question'],
        'updated': DateTime(2026).toIso8601String(),
      });
      expect(conversation.messages.single.question, 'Old question');
      expect(conversation.messages.single.error, contains('Retry'));
      conversation.messages.single.sending = true;
      final restored = ChatConversation.fromJson(conversation.toJson());
      expect(restored.messages.single.sending, false);
      expect(restored.messages.single.error, isNotNull);
    },
  );

  test(
    'API sends context, accepts matching response IDs and rejects mismatches',
    () async {
      final turn = ChatTurn(
        question: 'Where does it live?',
        identification: {'species_id': 29},
      );
      final api = ChatApi(
        client: MockClient((request) async {
          expect(jsonDecode(request.body)['identification']['species_id'], 29);
          return answer(request);
        }),
      );
      expect((await api.send('chat', turn)).citations.single['n'], 1);
      api.close();
      final invalid = ChatApi(
        client: MockClient(
          (request) async => http.Response(
            jsonEncode({
              'conversation_id': 'wrong',
              'message_id': turn.id,
              'answer': 'x',
              'route': 'rag',
            }),
            200,
          ),
        ),
      );
      await expectLater(
        invalid.send('chat', turn),
        throwsA(isA<ChatApiError>()),
      );
      invalid.close();
    },
  );

  testWidgets(
    'Failure retries the same turn and saves the answer with sources',
    (tester) async {
      final requests = <String>[];
      final api = ChatApi(
        client: MockClient((request) async {
          requests.add(request.body);
          return requests.length == 1
              ? http.Response('{}', 503)
              : answer(request);
        }),
      );
      await tester.pumpWidget(
        MaterialApp(
          theme: SerpentGuardApp.theme(Brightness.light),
          home: ChatScreen(api: api),
        ),
      );
      await tester.pumpAndSettle();
      await tester.enterText(
        find.byType(TextField),
        'How can I prevent bites?',
      );
      await tester.pump();
      await tester.tap(find.byTooltip('Send question'));
      await tester.pumpAndSettle();
      expect(find.text('Retry'), findsOneWidget);
      await tester.tap(find.text('Retry'));
      await tester.pumpAndSettle();
      expect(requests[0], requests[1]);
      expect(find.text('How can I prevent bites?'), findsOneWidget);
      expect(find.text('Sources · 1'), findsOneWidget);
      final saved = (await SharedPreferences.getInstance()).getString(
        'chat_history_v1',
      )!;
      expect(saved, contains('Source-backed answer'));
      api.close();
    },
  );

  testWidgets(
    'A pending response stays in its original conversation after New chat',
    (tester) async {
      final pending = Completer<http.Response>();
      late http.Request request;
      final api = ChatApi(
        client: MockClient((value) {
          request = value;
          return pending.future;
        }),
      );
      await tester.pumpWidget(
        MaterialApp(
          theme: SerpentGuardApp.theme(Brightness.dark),
          home: ChatScreen(api: api),
        ),
      );
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField), 'First conversation');
      await tester.pump();
      await tester.tap(find.byTooltip('Send question'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));
      await tester.tap(find.byTooltip('New chat'));
      pending.complete(answer(request));
      await tester.pumpAndSettle();
      expect(find.text('What would you like to know?'), findsOneWidget);
      expect(find.text('Sources · 1'), findsNothing);
      await tester.tap(find.byTooltip('Chat history'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('First conversation'));
      await tester.pumpAndSettle();
      expect(find.text('Sources · 1'), findsOneWidget);
      api.close();
    },
  );
}
