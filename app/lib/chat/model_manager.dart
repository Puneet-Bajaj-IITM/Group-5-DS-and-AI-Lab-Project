import 'dart:async';
import 'dart:io';
import 'dart:isolate';

import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

enum ModelState { checking, missing, downloading, verifying, ready, failed }

/// Finds, downloads and checks the Gemma 4 E2B model file (it is far too big for the APK).
///
/// Where it looks, in order:
///  1. the app's documents folder, where flutter_gemma keeps models it installed itself;
///  2. `Android/data/<app id>/files/models/` on the phone's storage (the folder to `adb push` the file to);
///  3. the app's private `models` folder (where an in-app download goes when the folder above is missing).
/// A file only counts when its size is exactly [expectedBytes]. The in-app download resumes from a `.part` file,
/// can be cancelled, and is checked against [sha256Hex] when it finishes.
class ChatModelManager extends ChangeNotifier {
  ChatModelManager({
    this._client,
    this.fileName = defaultFileName,
    this.expectedBytes = defaultBytes,
    this.sha256Hex = defaultSha256,
    this.url = defaultUrl,
    Future<List<Directory>> Function()? searchDirs,
    Future<Directory> Function()? downloadDir,
  }) : _searchDirs = searchDirs ?? _platformSearchDirs,
       _downloadDir = downloadDir ?? _platformDownloadDir;

  static const defaultFileName = 'gemma-4-E2B-it.litertlm';
  static const defaultBytes = 2588147712;
  static const defaultSha256 = '181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c';
  static const defaultUrl =
      'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm';

  final String fileName, url;
  final int expectedBytes;

  /// Null skips the checksum (tests).
  final String? sha256Hex;
  final http.Client? _client;
  final Future<List<Directory>> Function() _searchDirs;
  final Future<Directory> Function() _downloadDir;

  ModelState state = ModelState.checking;

  /// Where the finished model file is, once [state] is [ModelState.ready].
  String? path;

  /// Bytes received so far while downloading.
  int bytesDone = 0;

  /// What went wrong, or a note such as "Download paused".
  String? message;
  bool _cancelled = false;
  bool _busy = false;

  double get progress => expectedBytes == 0 ? 0 : (bytesDone / expectedBytes).clamp(0.0, 1.0);
  bool get ready => state == ModelState.ready;
  bool get downloading => state == ModelState.downloading || state == ModelState.verifying;

  static Future<List<Directory>> _platformSearchDirs() async {
    final dirs = <Directory>[];
    Future<void> add(Future<Directory?> Function() find, [String? sub]) async {
      try {
        final dir = await find();
        if (dir != null) dirs.add(sub == null ? dir : Directory('${dir.path}/$sub'));
      } catch (_) {}
    }

    await add(getApplicationDocumentsDirectory);
    await add(getExternalStorageDirectory, 'models');
    await add(getApplicationSupportDirectory, 'models');
    return dirs;
  }

  static Future<Directory> _platformDownloadDir() async {
    Directory? base;
    try {
      base = await getExternalStorageDirectory();
    } catch (_) {}
    base ??= await getApplicationSupportDirectory();
    return Directory('${base.path}/models');
  }

  /// Looks for the model file again (after a download, an `adb push`, or when the chat opens).
  Future<void> refresh() async {
    if (_busy) return;
    final found = await _locate();
    // A download may have started while the folders were being searched: leave its state and .part alone.
    if (_busy) return;
    if (found != null) {
      path = found;
      state = ModelState.ready;
      message = null;
      await _removeStalePart();
    } else if (state != ModelState.failed) {
      state = ModelState.missing;
    }
    notifyListeners();
  }

  /// A model that is already complete makes a half-finished download useless (it can be hundreds of MB).
  /// Only called while no download is running.
  Future<void> _removeStalePart() async {
    try {
      final part = File('${(await _downloadDir()).path}/$fileName.part');
      if (await part.exists()) await part.delete();
    } catch (_) {}
  }

  Future<String?> _locate() async {
    try {
      for (final dir in await _searchDirs()) {
        final file = File('${dir.path}/$fileName');
        if (await file.exists() && await file.length() == expectedBytes) return file.path;
      }
    } catch (_) {}
    return null;
  }

  /// Downloads (or resumes) the model. Progress is in [bytesDone] / [progress].
  Future<void> download() async {
    if (_busy || ready) return;
    _busy = true;
    _cancelled = false;
    message = null;
    state = ModelState.downloading;
    notifyListeners();
    final client = _client ?? http.Client();
    try {
      final dir = await _downloadDir();
      await dir.create(recursive: true);
      final part = File('${dir.path}/$fileName.part');
      final done = await _fetch(client, part);
      if (!done) {
        state = ModelState.missing;
        message = 'Download paused. It will continue where it stopped.';
      } else {
        state = ModelState.verifying;
        notifyListeners();
        final expected = sha256Hex;
        if (expected != null && await _sha256Of(part.path) != expected) {
          await part.delete();
          bytesDone = 0;
          state = ModelState.failed;
          message = 'The downloaded file is damaged. Please download it again.';
        } else {
          final target = File('${dir.path}/$fileName');
          if (await target.exists()) await target.delete();
          await part.rename(target.path);
          path = target.path;
          state = ModelState.ready;
        }
      }
    } on SocketException {
      _failed('No connection. Connect to Wi-Fi and tap Resume.');
    } on TimeoutException {
      _failed('The connection stalled. Tap Resume to continue.');
    } on http.ClientException {
      _failed('The connection was lost. Tap Resume to continue.');
    } on FileSystemException catch (error) {
      _failed('Could not save the model (${error.osError?.message ?? error.message}). Free some space and retry.');
    } catch (error) {
      _failed('Download failed: $error');
    } finally {
      if (_client == null) client.close();
      _busy = false;
      notifyListeners();
    }
  }

  void _failed(String text) {
    state = ModelState.failed;
    message = text;
  }

  /// Stops a running download. The part already received is kept so [download] can resume it.
  void cancel() {
    if (state == ModelState.downloading) _cancelled = true;
  }

  /// Returns false when cancelled, true when the whole file is on disk.
  Future<bool> _fetch(http.Client client, File part, {bool retried = false}) async {
    var have = await part.exists() ? await part.length() : 0;
    if (have > expectedBytes) {
      await part.delete();
      have = 0;
    }
    bytesDone = have;
    if (have == expectedBytes) return true;
    final request = http.Request('GET', Uri.parse(url));
    if (have > 0) request.headers['Range'] = 'bytes=$have-';
    final response = await client.send(request).timeout(const Duration(seconds: 30));
    if (response.statusCode == 416 && !retried) {
      // The server does not accept our resume point: start again.
      await response.stream.drain<void>();
      await part.delete();
      return _fetch(client, part, retried: true);
    }
    if (response.statusCode != 200 && response.statusCode != 206) {
      await response.stream.drain<void>();
      throw HttpException('the server answered ${response.statusCode}');
    }
    final resuming = response.statusCode == 206 && have > 0;
    if (!resuming) bytesDone = 0;
    final sink = part.openWrite(mode: resuming ? FileMode.append : FileMode.write);
    var lastNotified = DateTime.now();
    try {
      await for (final chunk in response.stream.timeout(const Duration(seconds: 30))) {
        if (_cancelled) break;
        sink.add(chunk);
        bytesDone += chunk.length;
        final now = DateTime.now();
        if (now.difference(lastNotified) > const Duration(milliseconds: 300)) {
          lastNotified = now;
          notifyListeners();
        }
      }
      await sink.flush();
    } finally {
      await sink.close();
    }
    if (_cancelled) return false;
    if (bytesDone != expectedBytes) {
      throw http.ClientException('the file ended early ($bytesDone of $expectedBytes bytes)');
    }
    return true;
  }

  static Future<String> _sha256Of(String path) => Isolate.run(() async {
    final digest = await sha256.bind(File(path).openRead()).first;
    return digest.toString();
  });
}
