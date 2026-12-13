import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:serpentguard/chat/model_manager.dart';

void main() {
  late Directory dir;
  final body = List<int>.generate(1000, (i) => i % 251);
  final sha = sha256.convert(body).toString();

  setUp(() => dir = Directory.systemTemp.createTempSync('model_manager'));
  tearDown(() => dir.deleteSync(recursive: true));

  ChatModelManager manager(http.Client? client, {String? checksum, List<Directory>? search}) => ChatModelManager(
    client: client,
    fileName: 'm.bin',
    expectedBytes: body.length,
    sha256Hex: checksum ?? sha,
    url: 'https://example.org/m.bin',
    searchDirs: () async => search ?? [dir],
    downloadDir: () async => dir,
  );

  http.StreamedResponse streamed(List<int> bytes, int status, {int chunk = 100}) => http.StreamedResponse(
    Stream.fromIterable([for (var i = 0; i < bytes.length; i += chunk) bytes.sublist(i, (i + chunk).clamp(0, bytes.length))]),
    status,
    contentLength: bytes.length,
  );

  test('A missing file is reported as missing; a file of the wrong size is not ready', () async {
    final m = manager(null);
    await m.refresh();
    expect(m.state, ModelState.missing);
    File('${dir.path}/m.bin').writeAsBytesSync(body.sublist(0, 10));
    await m.refresh();
    expect(m.state, ModelState.missing);
    File('${dir.path}/m.bin').writeAsBytesSync(body);
    await m.refresh();
    expect(m.ready, isTrue);
    expect(m.path, '${dir.path}/m.bin');
  });

  test('A leftover .part file is removed once the full model is found, and kept while the model is missing', () async {
    final part = File('${dir.path}/m.bin.part')..writeAsBytesSync(body.sublist(0, 300));
    final m = manager(null);
    await m.refresh();
    expect(m.state, ModelState.missing);
    expect(part.existsSync(), isTrue);
    File('${dir.path}/m.bin').writeAsBytesSync(body);
    await m.refresh();
    expect(m.ready, isTrue);
    expect(part.existsSync(), isFalse);
  });

  test('A refresh that was still searching when a download started leaves the download alone', () async {
    File('${dir.path}/m.bin').writeAsBytesSync(body); // pushed by hand, while the download below is running
    final part = File('${dir.path}/m.bin.part')..writeAsBytesSync(body.sublist(0, 300));
    final searching = Completer<void>();
    final started = Completer<void>();
    final more = Completer<void>();
    final m = ChatModelManager(
      client: MockClient.streaming((request, _) async {
        Stream<List<int>> slow() async* {
          yield body.sublist(300, 400);
          started.complete();
          await more.future;
          yield body.sublist(400);
        }

        return http.StreamedResponse(slow(), 206, contentLength: body.length - 300);
      }),
      fileName: 'm.bin',
      expectedBytes: body.length,
      sha256Hex: sha,
      searchDirs: () async {
        await searching.future;
        return [dir];
      },
      downloadDir: () async => dir,
    );
    final refresh = m.refresh(); // waits in the folder search
    final download = m.download();
    await started.future;
    searching.complete();
    await refresh;
    expect(m.state, ModelState.downloading);
    expect(part.existsSync(), isTrue);
    more.complete();
    await download;
    expect(m.ready, isTrue);
    expect(part.existsSync(), isFalse);
  });

  test('A full download is checked and installed', () async {
    final seen = <http.BaseRequest>[];
    final m = manager(MockClient.streaming((request, _) async {
      seen.add(request);
      return streamed(body, 200);
    }));
    await m.download();
    expect(m.state, ModelState.ready);
    expect(File(m.path!).readAsBytesSync(), body);
    expect(File('${dir.path}/m.bin.part').existsSync(), isFalse);
    expect(seen.single.headers.containsKey('Range'), isFalse);
    expect(m.progress, 1.0);
  });

  test('A download resumes from the part already on disk', () async {
    File('${dir.path}/m.bin.part').writeAsBytesSync(body.sublist(0, 400));
    late http.BaseRequest seen;
    final m = manager(MockClient.streaming((request, _) async {
      seen = request;
      return streamed(body.sublist(400), 206);
    }));
    await m.download();
    expect(seen.headers['Range'], 'bytes=400-');
    expect(m.state, ModelState.ready);
    expect(File(m.path!).readAsBytesSync(), body);
  });

  test('A server that ignores the range starts again from zero', () async {
    File('${dir.path}/m.bin.part').writeAsBytesSync(body.sublist(0, 400));
    final m = manager(MockClient.streaming((request, _) async => streamed(body, 200)));
    await m.download();
    expect(m.state, ModelState.ready);
    expect(File(m.path!).readAsBytesSync(), body);
  });

  test('Cancel keeps the part, and the next download finishes the file', () async {
    final started = Completer<void>();
    final more = Completer<void>();
    late ChatModelManager m;
    m = manager(MockClient.streaming((request, _) async {
      if (request.headers.containsKey('Range')) return streamed(body.sublist(300), 206);
      Stream<List<int>> slow() async* {
        yield body.sublist(0, 300);
        started.complete();
        await more.future;
        yield body.sublist(300, 400);
      }

      return http.StreamedResponse(slow(), 200, contentLength: body.length);
    }));
    final running = m.download();
    await started.future;
    m.cancel();
    more.complete();
    await running;
    expect(m.state, ModelState.missing);
    expect(m.message, contains('paused'));
    expect(File('${dir.path}/m.bin.part').lengthSync(), greaterThanOrEqualTo(300));
    expect(File('${dir.path}/m.bin').existsSync(), isFalse);
    // Resume with whatever length the part ended at.
    final have = File('${dir.path}/m.bin.part').lengthSync();
    final resumed = manager(MockClient.streaming((request, _) async {
      expect(request.headers['Range'], 'bytes=$have-');
      return streamed(body.sublist(have), 206);
    }));
    await resumed.download();
    expect(resumed.ready, isTrue);
    expect(File(resumed.path!).readAsBytesSync(), body);
  });

  test('A damaged file fails the checksum and is removed', () async {
    final m = manager(
      MockClient.streaming((request, _) async => streamed(body, 200)),
      checksum: sha.replaceRange(0, 1, sha[0] == 'a' ? 'b' : 'a'),
    );
    await m.download();
    expect(m.state, ModelState.failed);
    expect(m.message, contains('damaged'));
    expect(File('${dir.path}/m.bin.part').existsSync(), isFalse);
    expect(File('${dir.path}/m.bin').existsSync(), isFalse);
  });

  test('A lost connection is a failure the user can resume', () async {
    final m = manager(MockClient.streaming((request, _) async => throw const SocketException('offline')));
    await m.download();
    expect(m.state, ModelState.failed);
    expect(m.message, contains('Resume'));
    final fine = manager(MockClient.streaming((request, _) async => streamed(body, 200)));
    await fine.download();
    expect(fine.ready, isTrue);
  });

  test('An error answer from the server is a failure', () async {
    final m = manager(MockClient.streaming((request, _) async => streamed(utf8.encode('no'), 403)));
    await m.download();
    expect(m.state, ModelState.failed);
    expect(File('${dir.path}/m.bin').existsSync(), isFalse);
  });
}
