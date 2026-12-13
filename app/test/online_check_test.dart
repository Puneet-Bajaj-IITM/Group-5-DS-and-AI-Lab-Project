import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:serpentguard/models/species.dart';
import 'package:serpentguard/models/verdict.dart';
import 'package:serpentguard/services/online_check.dart';

/// The "Check online" client against the Space's Gradio API, with the answer the Space really
/// gave for deploy/space/examples/cobra.jpg (2026-12-12) and a fake HTTP server.
const _markdown = '## Dangerous\n\nKeep away. If anyone is bitten, go to hospital now.\n\n**Why:** WHO Category 1.\n\n---\n\n'
    '**This tool cannot replace medical care.**';
final _complete = jsonEncode([
  _markdown,
  {
    'label': 'Spectacled (Indian) cobra (Naja naja)',
    'confidences': [
      {'label': 'Spectacled (Indian) cobra (Naja naja)', 'confidence': 0.5895334967057807},
      {'label': 'Ptyas korros', 'confidence': 0.11572202600065938},
      {'label': 'Ahaetulla prasina', 'confidence': 0.058195013392853885},
    ],
  },
  {'path': '/tmp/gradio/x/image.webp', 'meta': {'_type': 'gradio.FileData'}},
]);

MockClient _space({String? streamBody, Duration? delay, int uploadStatus = 200}) => MockClient.streaming((request, body) async {
      if (delay != null) await Future<void>.delayed(delay);
      http.StreamedResponse reply(String text, [int status = 200]) =>
          http.StreamedResponse(Stream.value(utf8.encode(text)), status);
      final path = request.url.path;
      expect(request.url.scheme, 'https');
      if (path == '/gradio_api/upload') return reply(jsonEncode(['/tmp/gradio/a/photo.jpg']), uploadStatus);
      if (path == '/gradio_api/call/check_1') {
        final sent = jsonDecode(utf8.decode(await body.expand((c) => c).toList())) as Map;
        expect(((sent['data'] as List).first as Map)['path'], '/tmp/gradio/a/photo.jpg');
        return reply(jsonEncode({'event_id': 'abc'}));
      }
      if (path == '/gradio_api/call/check_1/abc') return reply(streamBody ?? 'event: complete\ndata: $_complete\n\n');
      return reply('not found', 404);
    });

void main() {
  test('parses the Space answer: verdict, why and the top 3', () async {
    final answer = await OnlineCheck(client: _space()).check(Uint8List.fromList([1, 2, 3]));
    expect(answer.title, 'Dangerous');
    expect(answer.verdict, Verdict.dangerous);
    expect(answer.why, 'WHO Category 1.');
    expect(answer.top3.length, 3);
    expect(answer.top3.first.scientificName, 'Naja naja');
    expect(answer.top3[1].scientificName, 'Ptyas korros');
    expect(answer.top3.first.confidence, closeTo(0.5895, 1e-4));
  });

  test('maps to an Identification with the app catalog and is marked online', () {
    final catalog = SpeciesCatalog([
      const Species(id: 0, name: 'Naja naja', commonName: 'Spectacled (Indian) cobra', genus: 'Naja', family: 'Elapidae', who: WhoCategory.category1, dangerous: true),
      const Species(id: 1, name: 'Ptyas korros', commonName: null, genus: 'Ptyas', family: 'Colubridae', who: WhoCategory.notListed, dangerous: false),
    ]);
    final id = OnlineCheck.parseResult(jsonDecode(_complete)).toIdentification(catalog);
    expect(id.online, isTrue);
    expect(id.verdict, Verdict.dangerous);
    expect(id.top.map((t) => t.species.name), ['Naja naja', 'Ptyas korros']); // a species the catalog lacks is left out
    expect(id.snakeFound, isTrue);
  });

  test('the headings map to verdicts; no snake has no species', () {
    OnlineAnswer a(String title) => OnlineCheck.parseResult(['## $title\n\ntext', {'label': null, 'confidences': null}, null]);
    expect(a('Not on the WHO list').verdict, Verdict.notListed);
    expect(a('Unknown: could be dangerous').verdict, Verdict.unknown);
    final none = a('No snake found');
    expect(none.noSnake, isTrue);
    final id = none.toIdentification(SpeciesCatalog(const []));
    expect(id.snakeFound, isFalse);
    expect(id.online, isTrue);
    expect(a('Could not check this photo').failed, isTrue);
  });

  test('an error event, a bad status and a timeout all throw OnlineCheckException (the app then uses the on-device result)', () async {
    final photo = Uint8List(4);
    await expectLater(OnlineCheck(client: _space(streamBody: 'event: error\ndata: null\n\n')).check(photo), throwsA(isA<OnlineCheckException>()));
    await expectLater(OnlineCheck(client: _space(uploadStatus: 500)).check(photo), throwsA(isA<OnlineCheckException>()));
    await expectLater(
        OnlineCheck(client: _space(delay: const Duration(seconds: 2))).check(photo, timeout: const Duration(milliseconds: 100)),
        throwsA(isA<OnlineCheckException>().having((e) => e.message, 'message', contains('longer than'))));
    await expectLater(
        OnlineCheck(client: MockClient((r) async => throw http.ClientException('no route to host'))).check(photo),
        throwsA(isA<OnlineCheckException>()));
  });

  test('the app only talks to the Space over HTTPS', () {
    expect(OnlineCheck.space.scheme, 'https');
  });
}
