import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:http/http.dart' as http;

/// The golden photos for the integration tests (credited CC images, not in git).
///
/// Spec: `--dart-define=GOLDEN_PHOTOS_FILE=/data/local/tmp/golden_photos.json` (a copy of
/// test/golden/golden_photos.json). Pixels: from `--dart-define=GOLDEN_PHOTO_DIR=/data/local/tmp/golden_photos`
/// (`<photo_id>.jpg`, made by `python3 tool/m6/fetch_golden_photos.py` and pushed with adb: a phone
/// without internet needs this), else downloaded from the URLs in the spec. SHA-1 is always checked.
const _specFile = String.fromEnvironment('GOLDEN_PHOTOS_FILE');
const _photoDir = String.fromEnvironment('GOLDEN_PHOTO_DIR');

class GoldenPhoto {
  const GoldenPhoto(this.id, this.set, this.bytes, this.spec);
  final String id, set;
  final Uint8List bytes;
  final Map<String, dynamic> spec;
}

bool get goldenPhotosGiven => _specFile.isNotEmpty;

Future<List<GoldenPhoto>> loadGoldenPhotos() async {
  if (_specFile.isEmpty) return const [];
  final spec = jsonDecode(File(_specFile).readAsStringSync()) as Map<String, dynamic>;
  final out = <GoldenPhoto>[];
  for (final p in (spec['photos'] as List).cast<Map<String, dynamic>>()) {
    final id = '${p['photo_id']}';
    Uint8List? bytes;
    if (_photoDir.isNotEmpty && File('$_photoDir/$id.jpg').existsSync()) {
      bytes = File('$_photoDir/$id.jpg').readAsBytesSync();
    } else {
      bytes = (await http.get(Uri.parse(p['url'] as String),
              headers: {'User-Agent': 'SerpentGuard-test/0.1 (student research app)'}))
          .bodyBytes;
    }
    if (sha1.convert(bytes).toString() != p['sha1']) throw StateError('$id.jpg is not the golden photo');
    out.add(GoldenPhoto(id, '${p['set']}', bytes, p));
  }
  return out;
}
