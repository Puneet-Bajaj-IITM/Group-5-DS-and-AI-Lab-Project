import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

import '../models/species.dart';
import '../models/verdict.dart';

/// The optional "Check online" demo: the same models, run on the project's
/// Hugging Face Space (deploy/space) instead of on the phone. The photo is
/// UPLOADED to the Space, so this is only used when the person switches it on.
///
/// The Space is a Gradio 6 app. Its HTTP API (read from `/gradio_api/info`,
/// endpoint `/check_1`, one input "Your photo", three outputs):
///   1. `POST /gradio_api/upload`            multipart field `files`  -> `["<server path>"]`
///   2. `POST /gradio_api/call/check_1`      `{"data":[{"path":"<server path>","meta":{"_type":"gradio.FileData"}}]}`
///                                           -> `{"event_id":"..."}`
///   3. `GET  /gradio_api/call/check_1/<id>` event stream, ends with `event: complete` and
///      `data: [markdown, {label, confidences:[{label, confidence}]}, {image}]`, or `event: error`.
/// The markdown starts with `## <title>`: Dangerous, Not on the WHO list, "Unknown: could be
/// dangerous", No snake found, or Could not check this photo. The label list is the top 3
/// species as "Common name (Scientific name)" (or just the scientific name).
/// No token or secret is used; the Space is public. HTTPS only.
class OnlineCheck {
  OnlineCheck({http.Client? client, Uri? base}) : _client = client ?? http.Client(), base = base ?? space;

  static final Uri space = Uri.parse('https://puneet-bajaj-iitm-serpentguard.hf.space');
  static const endpoint = 'check_1';

  /// How long the whole check may take before the app falls back to the on-device result.
  static const defaultTimeout = Duration(seconds: 10);

  final http.Client _client;
  final Uri base;

  Uri _url(String path) => base.replace(path: path);

  void close() => _client.close();

  /// Uploads [photo] (a JPEG or PNG) and returns the Space's answer, or throws
  /// [OnlineCheckException] (no connection, timeout, an error from the Space, or an answer that
  /// does not look like the expected one). The whole exchange must finish within [timeout].
  Future<OnlineAnswer> check(Uint8List photo, {String fileName = 'photo.jpg', Duration timeout = defaultTimeout}) async {
    final clock = Stopwatch()..start();
    try {
      final answer = await _check(photo, fileName).timeout(timeout);
      return OnlineAnswer(
        title: answer.title,
        markdown: answer.markdown,
        top3: answer.top3,
        elapsed: clock.elapsed,
      );
    } on OnlineCheckException {
      rethrow;
    } on TimeoutException {
      throw OnlineCheckException('the online check took longer than ${timeout.inSeconds} s');
    } catch (e) {
      throw OnlineCheckException('$e');
    }
  }

  Future<OnlineAnswer> _check(Uint8List photo, String fileName) async {
    // 1. upload the photo
    final up = http.MultipartRequest('POST', _url('/gradio_api/upload'))
      ..files.add(http.MultipartFile.fromBytes('files', photo, filename: fileName));
    final upResponse = await http.Response.fromStream(await _client.send(up));
    if (upResponse.statusCode != 200) throw OnlineCheckException('upload failed (HTTP ${upResponse.statusCode})');
    final paths = jsonDecode(upResponse.body);
    if (paths is! List || paths.isEmpty || paths.first is! String) {
      throw OnlineCheckException('unexpected upload answer');
    }

    // 2. start the check
    final call = await _client.post(
      _url('/gradio_api/call/$endpoint'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'data': [
          {
            'path': paths.first,
            'meta': {'_type': 'gradio.FileData'},
          },
        ],
      }),
    );
    if (call.statusCode != 200) throw OnlineCheckException('the Space refused the check (HTTP ${call.statusCode})');
    final id = (jsonDecode(call.body) as Map)['event_id'];
    if (id is! String) throw OnlineCheckException('unexpected answer from the Space');

    // 3. read the event stream until the result
    final request = http.Request('GET', _url('/gradio_api/call/$endpoint/$id'));
    final response = await _client.send(request);
    if (response.statusCode != 200) throw OnlineCheckException('the Space gave HTTP ${response.statusCode}');
    final body = await response.stream.bytesToString();
    return parseEvents(body);
  }

  /// Reads the Gradio event stream text of a finished call.
  static OnlineAnswer parseEvents(String stream) {
    String? event;
    for (final line in const LineSplitter().convert(stream)) {
      if (line.startsWith('event:')) {
        event = line.substring(6).trim();
      } else if (line.startsWith('data:')) {
        final data = line.substring(5).trim();
        if (event == 'error') throw OnlineCheckException('the Space reported an error: $data');
        if (event == 'complete') return parseResult(jsonDecode(data));
      }
    }
    throw OnlineCheckException('the Space gave no result');
  }

  /// The `data` of a complete event: [markdown, label, image].
  static OnlineAnswer parseResult(Object? data) {
    if (data is! List || data.length < 2 || data[0] is! String) {
      throw OnlineCheckException('unexpected result from the Space');
    }
    final markdown = data[0] as String;
    final heading = RegExp(r'^##\s*(.+)$', multiLine: true).firstMatch(markdown)?.group(1)?.trim();
    if (heading == null) throw OnlineCheckException('the Space result has no verdict');
    final labels = data[1];
    final top3 = <OnlineSpecies>[];
    if (labels is Map && labels['confidences'] is List) {
      for (final c in labels['confidences'] as List) {
        if (c is Map && c['label'] is String && c['confidence'] is num) {
          top3.add(OnlineSpecies(c['label'] as String, (c['confidence'] as num).toDouble()));
        }
      }
    }
    return OnlineAnswer(title: heading, markdown: markdown, top3: top3, elapsed: Duration.zero);
  }
}

class OnlineCheckException implements Exception {
  OnlineCheckException(this.message);
  final String message;

  @override
  String toString() => message;
}

class OnlineSpecies {
  const OnlineSpecies(this.label, this.confidence);

  /// "Spectacled (Indian) cobra (Naja naja)", or just "Ptyas korros".
  final String label;
  final double confidence;

  /// The scientific name: the last parenthesis, else the whole label.
  String get scientificName {
    final m = RegExp(r'\(([^()]+)\)\s*$').firstMatch(label);
    return (m == null ? label : m.group(1)!).trim();
  }
}

/// The Space's answer for one photo.
class OnlineAnswer {
  const OnlineAnswer({required this.title, required this.markdown, required this.top3, required this.elapsed});

  /// The heading: "Dangerous", "Not on the WHO list", "Unknown: could be dangerous", "No snake found"
  /// or "Could not check this photo".
  final String title;
  final String markdown;
  final List<OnlineSpecies> top3;
  final Duration elapsed;

  bool get noSnake => title.startsWith('No snake');
  bool get failed => title.startsWith('Could not check');

  /// The app's verdict for this heading; null for "no snake" and for a failed check.
  Verdict? get verdict {
    if (title == 'Dangerous') return Verdict.dangerous;
    if (title == 'Not on the WHO list') return Verdict.notListed;
    if (title.startsWith('Unknown')) return Verdict.unknown;
    return null;
  }

  /// "Why" line of the markdown, if any.
  String? get why => RegExp(r'\*\*Why:\*\*\s*([^\n]+)').firstMatch(markdown)?.group(1)?.trim();

  /// The answer as the screens show an [Identification]: the Space's verdict and its top
  /// species (matched to the app's catalog by scientific name; a species the catalog does not
  /// have is left out). [Identification.online] marks it.
  Identification toIdentification(SpeciesCatalog catalog) {
    final byName = {for (final s in catalog.all) s.name.toLowerCase(): s};
    final top = <SpeciesScore>[
      for (final t in top3)
        if (byName[t.scientificName.toLowerCase()] != null) SpeciesScore(byName[t.scientificName.toLowerCase()]!, t.confidence),
    ];
    if (noSnake || verdict == null) {
      return Identification(
        verdict: Verdict.unknown,
        reason: 'No snake found',
        top: const [],
        isDemo: false,
        snakeFound: false,
        message: 'no snake',
        reasons: const ['no_snake'],
        online: true,
      );
    }
    final v = verdict!;
    return Identification(
      verdict: v,
      reason: why ?? (top.isEmpty ? v.title : 'Most likely ${top.first.species.displayName}'),
      top: top,
      isDemo: false,
      message: why == null ? title : '${v == Verdict.dangerous ? 'dangerous' : "we don't know"}: $why',
      online: true,
    );
  }
}
