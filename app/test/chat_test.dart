import 'dart:async';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:serpentguard/app.dart';
import 'package:serpentguard/chat/chat_engine.dart';
import 'package:serpentguard/chat/model_manager.dart';
import 'package:serpentguard/models/chat.dart';
import 'package:serpentguard/models/last_capture.dart';
import 'package:serpentguard/models/verdict.dart';
import 'package:serpentguard/screens/chat_screen.dart';
import 'package:serpentguard/services/classifier.dart';
import 'package:serpentguard/services/store.dart';
import 'package:serpentguard/state/app_state.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'helpers.dart';

/// An engine that answers from a script instead of the knowledge pack and the model.
class FakeEngine extends ChatEngine {
  FakeEngine(ChatModelManager models, {this.reply, this.failures = 0}) : super(models: models);

  final ChatReply? reply;
  int failures;
  int warmUps = 0;

  /// Texts sent to onPartial, then the answer waits for [hold] (when set).
  List<String> partials = const [];
  Completer<void>? hold;
  final calls = <({String question, Map<String, dynamic>? identification, List<Map<String, dynamic>> history})>[];

  @override
  Future<void> prepare() => models.refresh();

  @override
  Future<ChatReply> answer(
    String question, {
    List<Map<String, dynamic>> history = const [],
    Map<String, dynamic>? identification,
    void Function(String status)? onStatus,
    void Function(String partial)? onPartial,
  }) async {
    calls.add((question: question, identification: identification, history: history));
    onStatus?.call('Searching guidance…');
    for (final text in partials) {
      onPartial?.call(text);
    }
    if (hold != null) await hold!.future;
    if (failures > 0) {
      failures--;
      throw StateError('no');
    }
    return reply ??
        const ChatReply(
          answer: 'Source-backed answer. [1]',
          route: 'rag',
          citations: [
            {'n': 1, 'source_name': 'Test guideline', 'url': 'https://example.org', 'page': 1},
          ],
        );
  }

  @override
  Future<void> warmUp() async => warmUps++;

  @override
  Future<void> unloadModel() async {}
}

ChatModelManager missingModel(Directory dir) => ChatModelManager(
  searchDirs: () async => [dir],
  downloadDir: () async => dir,
);

void main() {
  late Directory empty;
  setUp(() {
    SharedPreferences.setMockInitialValues({});
    empty = Directory.systemTemp.createTempSync('chat_test');
  });
  tearDown(() => empty.deleteSync(recursive: true));

  test('Legacy questions survive migration and interrupted requests can retry', () {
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
  });

  test('A conversation keeps the snake it is about', () {
    final capture = LastCapture(
      time: DateTime(2026, 12, 1),
      source: CaptureSource.live,
      verdict: Verdict.dangerous,
      isDemo: false,
      speciesId: 29,
      name: 'Spectacled cobra',
      confidence: 0.8,
    );
    final restored = ChatConversation.fromJson(ChatConversation(capture: capture).toJson());
    expect(restored.capture?.speciesId, 29);
    expect(restored.capture?.source, CaptureSource.live);
  });

  Future<AppState> appState({LastCapture? capture}) async {
    final catalog = loadCatalog();
    final state = AppState(
      catalog: catalog,
      classifier: DemoClassifier(catalog, loadRules()),
      store: await Store.open(),
    );
    state.lastCapture = capture;
    return state;
  }

  Future<void> open(WidgetTester tester, FakeEngine engine, AppState state) async {
    await tester.pumpWidget(
      ChangeNotifierProvider<AppState>.value(
        value: state,
        child: MaterialApp(
          theme: SerpentGuardApp.theme(Brightness.light),
          home: ChatScreen(engine: engine),
        ),
      ),
    );
    // Let the engine look for the model file (real file access) and the history load.
    await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 100)));
    await tester.pump();
  }

  final lastCapture = LastCapture(
    time: DateTime.now().subtract(const Duration(minutes: 5)),
    source: CaptureSource.photo,
    verdict: Verdict.dangerous,
    isDemo: false,
    speciesId: 29,
    name: 'Spectacled cobra',
    confidence: 0.82,
  );

  Future<void> ask(WidgetTester tester, String question) async {
    await tester.enterText(find.byType(TextField), question);
    await tester.pump();
    await tester.tap(find.byTooltip('Send question'));
    await tester.pump();
    await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 100)));
    await tester.pumpAndSettle();
  }

  testWidgets('The chat is about the last capture, and "Don\'t use" drops it', (tester) async {
    final engine = FakeEngine(missingModel(empty));
    await open(tester, engine, await appState(capture: lastCapture));
    expect(find.text('About your last capture'), findsOneWidget);
    expect(find.textContaining('Spectacled cobra · Dangerous'), findsOneWidget);
    await ask(tester, 'Is this snake dangerous?');
    expect(engine.calls.single.identification?['species_id'], 29);
    expect(engine.calls.single.identification?['confidence'], 0.82);
    await tester.tap(find.text("Don't use"));
    await tester.pump();
    expect(find.text('About your last capture'), findsNothing);
    await ask(tester, 'And how do I stay safe?');
    expect(engine.calls.last.identification, isNull);
    // The second question still carries the first answer as history.
    expect(engine.calls.last.history, isNotEmpty);
  });

  testWidgets('Opening the chat warms the model up once, and closing it mid-way is harmless', (tester) async {
    final engine = FakeEngine(missingModel(empty));
    await open(tester, engine, await appState());
    expect(engine.warmUps, 1);
    await tester.pumpWidget(const SizedBox());
    await tester.pump();
    expect(tester.takeException(), isNull);
  });

  testWidgets('Closing the chat while an answer is being written leaves no timer behind', (tester) async {
    final engine = FakeEngine(missingModel(empty))
      ..partials = ['One', 'One two', 'One two three']
      ..hold = Completer<void>();
    await open(tester, engine, await appState());
    await tester.enterText(find.byType(TextField), 'What should I do?');
    await tester.pump();
    await tester.tap(find.byTooltip('Send question'));
    await tester.pump();
    await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 20)));
    await tester.pump();
    // The updates came faster than the 50 ms redraw, so a redraw timer is waiting.
    // The chat closes while the answer is still being written. The test fails if the timer is left running.
    await tester.pumpWidget(const SizedBox());
    expect(tester.takeException(), isNull);
  });

  testWidgets('A finished answer shows bullets, and the [n] in a bullet opens its source', (tester) async {
    final engine = FakeEngine(
      missingModel(empty),
      reply: const ChatReply(
        answer: 'Precautions:\n\n*   Keep a safe distance [1].\n*   Watch *where* you step [1].',
        route: 'rag',
        citations: [
          {'n': 1, 'source_name': 'Test guideline', 'url': 'https://example.org', 'page': 1},
        ],
      ),
    );
    await open(tester, engine, await appState());
    await ask(tester, 'What should I do?');
    expect(find.text('\u2022'), findsNWidgets(2));
    expect(find.textContaining('Keep a safe distance', findRichText: true), findsOneWidget);
    expect(find.textContaining('*where*', findRichText: true), findsNothing); // the marks are not shown
    expect(find.text('[1]'), findsNWidgets(2));
    await tester.tap(find.text('[1]').first);
    await tester.pumpAndSettle();
    expect(find.text('Open original source'), findsOneWidget);
  });

  testWidgets('Without a capture there is no header and no snake is sent', (tester) async {
    final engine = FakeEngine(missingModel(empty));
    await open(tester, engine, await appState());
    expect(find.text('About your last capture'), findsNothing);
    await ask(tester, 'How can I prevent bites?');
    expect(engine.calls.single.identification, isNull);
    expect(find.text('How can I prevent bites?'), findsOneWidget);
    expect(find.text('Sources · 1'), findsOneWidget);
    final saved = (await SharedPreferences.getInstance()).getString('chat_history_v1')!;
    expect(saved, contains('Source-backed answer'));
  });

  testWidgets('A capture passed in by a result screen is used instead of the last one', (tester) async {
    final engine = FakeEngine(missingModel(empty));
    final state = await appState(capture: lastCapture);
    final other = LastCapture(
      time: DateTime.now(),
      source: CaptureSource.video,
      verdict: Verdict.notListed,
      isDemo: false,
      speciesId: 3,
      name: 'Rat snake',
    );
    await tester.pumpWidget(
      ChangeNotifierProvider<AppState>.value(
        value: state,
        child: MaterialApp(
          theme: SerpentGuardApp.theme(Brightness.light),
          home: ChatScreen(capture: other, engine: engine),
        ),
      ),
    );
    await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 100)));
    await tester.pump();
    expect(find.text('About this snake'), findsOneWidget);
    expect(find.textContaining('Rat snake'), findsOneWidget);
    expect(find.textContaining('Spectacled'), findsNothing);
  });

  testWidgets('A failed answer can be retried', (tester) async {
    final engine = FakeEngine(missingModel(empty), failures: 1);
    await open(tester, engine, await appState());
    await ask(tester, 'How can I prevent bites?');
    expect(find.text('Retry'), findsOneWidget);
    await tester.tap(find.text('Retry'));
    await tester.pump();
    await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 100)));
    await tester.pumpAndSettle();
    expect(engine.calls, hasLength(2));
    expect(find.text('Sources · 1'), findsOneWidget);
  });

  testWidgets('An emergency shows the cards and the SOS shortcut', (tester) async {
    final engine = FakeEngine(
      missingModel(empty),
      reply: const ChatReply(
        answer: '',
        route: 'emergency',
        cards: [
          {'title': 'Call for help now', 'text': 'Keep the person still.'},
        ],
      ),
    );
    await open(tester, engine, await appState());
    await ask(tester, 'My son was bitten by a cobra');
    expect(find.text('Call for help now'), findsOneWidget);
    expect(find.text('Open SOS'), findsWidgets);
  });

  testWidgets('Without the model the screen says answers are quick extracts and offers the download', (tester) async {
    final engine = FakeEngine(missingModel(empty));
    await open(tester, engine, await appState());
    expect(find.text('Offline quick answers (model not installed)'), findsOneWidget);
    expect(find.text('Download the chat model (2.6 GB, Wi-Fi)'), findsOneWidget);
  });

  testWidgets('With the model file in place the screen says answers are written on the phone', (tester) async {
    File('${empty.path}/m.bin').writeAsBytesSync(List.filled(64, 1));
    final models = ChatModelManager(
      fileName: 'm.bin',
      expectedBytes: 64,
      searchDirs: () async => [empty],
      downloadDir: () async => empty,
    );
    await tester.runAsync(models.refresh); // real file access, outside the test clock
    final engine = FakeEngine(models);
    await open(tester, engine, await appState());
    expect(find.text('Answers are written on this phone, offline.'), findsOneWidget);
    expect(find.textContaining('Download the chat model'), findsNothing);
  });

  test('The knowledge pack is bundled', () async {
    final data = await rootBundle.load('assets/chat/knowledge.json');
    expect(data.lengthInBytes, greaterThan(1000000));
  });
}
