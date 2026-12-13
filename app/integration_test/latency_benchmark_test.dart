import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'golden_loader.dart';
import 'package:integration_test/integration_test.dart';
import 'package:serpentguard/inference/decision.dart';
import 'package:serpentguard/inference/image_ops.dart';
import 'package:serpentguard/inference/native_pixels.dart';
import 'package:serpentguard/inference/pipeline.dart';
import 'package:serpentguard/services/online_check.dart';

/// F4: the latency benchmark. The same photos through
///   1. the on-device Dart pixel path     (native C off),
///   2. the on-device native pixel path   (native C on),
///   3. the Hugging Face Space            (first call = cold, then warm repeats),
/// with the median and p90 time per photo set and how often the verdict and the top-1 species agree.
///
/// One command (PowerShell, from app/): `tool/m6/run_phone_benchmarks.ps1 -Device SERIAL` runs this and the timing
/// test, pushes the photos and writes results/m6/latency/. By hand:
///   adb push test/golden/golden_photos.json /data/local/tmp/golden_photos.json
///   python tool/m6/fetch_golden_photos.py && adb push build/golden_photos /data/local/tmp/golden_photos
///   adb push ../deploy/space/examples /data/local/tmp/space_examples
///   flutter test integration_test/latency_benchmark_test.dart -d DEVICE \
///     --dart-define=GOLDEN_PHOTOS_FILE=/data/local/tmp/golden_photos.json \
///     --dart-define=GOLDEN_PHOTO_DIR=/data/local/tmp/golden_photos \
///     --dart-define=SPACE_EXAMPLES_DIR=/data/local/tmp/space_examples
/// Defines: ROUNDS (device runs per photo and path, default 10), SPACE=off (skip the Space),
/// SPACE_REPEATS (warm calls on the first photo, default 10).
/// Numbers are only meaningful on a charged phone with battery saver off, in a profile-like state.
/// The golden photos are validation-split / CC photos; the test split is never used.
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('latency: on-device Dart, on-device native, Hugging Face Space', (tester) async {
    const rounds = int.fromEnvironment('ROUNDS', defaultValue: 10);
    const spaceMode = String.fromEnvironment('SPACE', defaultValue: 'on');
    const spaceRepeats = int.fromEnvironment('SPACE_REPEATS', defaultValue: 10);
    const examplesDir = String.fromEnvironment('SPACE_EXAMPLES_DIR');
    final native = nativePixels();
    expect(native, isNotNull, reason: 'libsg_pixels.so did not load: ${NativePixels.unavailableReason}');

    // ---------------------------------------------------------------- the photos
    final photos = <(String, String, Uint8List)>[]; // (set, id, jpeg bytes)
    for (final g in await loadGoldenPhotos()) {
      photos.add(('golden', g.id, g.bytes));
    }
    if (examplesDir.isNotEmpty && Directory(examplesDir).existsSync()) {
      final files = Directory(examplesDir).listSync().whereType<File>().where((f) => f.path.endsWith('.jpg')).toList()
        ..sort((a, b) => a.path.compareTo(b.path));
      for (final f in files) {
        photos.add(('space_preset', f.uri.pathSegments.last.replaceAll('.jpg', ''), f.readAsBytesSync()));
      }
    }
    expect(photos, isNotEmpty, reason: 'give GOLDEN_PHOTOS_FILE and/or SPACE_EXAMPLES_DIR');

    final (settings, tables) = await SnakePipeline.loadConfig();
    expect(await SnakePipeline.modelsBundled(), isTrue, reason: 'the model files are not in assets/models');
    final pipeline = await SnakePipeline.load(settings, tables);
    final csv = <String>['set,photo,path,round,ms'];
    final agree = <String>['set,photo,path,verdict,top1,snake_p_or_conf'];

    String verdictOf(PipelineResult r) {
      if (!r.gate.snake) return 'no_snake';
      return switch (r.answer.label) {
        dangerousLabel => 'dangerous',
        notListedLabel => 'not_listed',
        _ => 'unknown',
      };
    }

    String top1Of(PipelineResult r) => r.answer.top3.isEmpty ? '-' : tables.species[r.answer.top3.first.classId];

    final onDevice = <String, (String, String)>{}; // "set/photo" -> (verdict, top1), from the Dart path
    try {
      for (final (set, id, bytes) in photos) {
        final clock = Stopwatch()..start();
        final rgb = await SnakePipeline.decode(bytes);
        csv.add('$set,$id,decode,0,${clock.elapsedMilliseconds}');
        // warm up both paths once, then alternate Dart / native so they share the phone's thermal state
        native!.enabled = false;
        await pipeline.run(rgb);
        native.enabled = true;
        await pipeline.run(rgb);
        for (var r = 0; r < rounds; r++) {
          native.enabled = false;
          final a = await pipeline.run(rgb);
          csv.add('$set,$id,device_dart,$r,${a.totalMs}');
          native.enabled = true;
          final b = await pipeline.run(rgb);
          csv.add('$set,$id,device_native,$r,${b.totalMs}');
          if (r == 0) {
            agree.add('$set,$id,device_dart,${verdictOf(a)},${top1Of(a)},${a.gate.snakeProbability?.toStringAsFixed(4) ?? ''}');
            agree.add('$set,$id,device_native,${verdictOf(b)},${top1Of(b)},${b.gate.snakeProbability?.toStringAsFixed(4) ?? ''}');
            onDevice['$set/$id'] = (verdictOf(a), top1Of(a));
          }
        }
      }
    } finally {
      native!.enabled = true;
      await pipeline.close();
    }

    // ---------------------------------------------------------------- the Space
    if (spaceMode != 'off') {
      final space = OnlineCheck();
      const generous = Duration(seconds: 90); // measure the real latency, not the app's 10 s fallback
      try {
        var first = true;
        for (final (set, id, bytes) in photos) {
          try {
            final a = await space.check(bytes, timeout: generous);
            csv.add('$set,$id,${first ? 'space_cold' : 'space_warm_once'},0,${a.elapsed.inMilliseconds}');
            first = false;
            final v = a.noSnake ? 'no_snake' : switch (a.verdict?.name) { 'dangerous' => 'dangerous', 'notListed' => 'not_listed', _ => 'unknown' };
            final top = a.top3.isEmpty || a.noSnake ? '-' : a.top3.first.scientificName;
            agree.add('$set,$id,space,$v,$top,${a.top3.isEmpty ? '' : a.top3.first.confidence.toStringAsFixed(4)}');
          } on OnlineCheckException catch (e) {
            csv.add('$set,$id,space_error,0,-1');
            // ignore: avoid_print
            print('space error on $set/$id: $e');
          }
        }
        // warm repeats on the first photo
        final (set0, id0, bytes0) = photos.first;
        for (var r = 0; r < spaceRepeats; r++) {
          try {
            final a = await space.check(bytes0, timeout: generous);
            csv.add('$set0,$id0,space_warm,$r,${a.elapsed.inMilliseconds}');
          } on OnlineCheckException catch (e) {
            csv.add('$set0,$id0,space_error,$r,-1');
            // ignore: avoid_print
            print('space error (repeat $r): $e');
          }
        }
      } finally {
        space.close();
      }
    }

    for (final l in csv) {
      // ignore: avoid_print
      print('LATENCY_CSV,$l');
    }
    for (final l in agree) {
      // ignore: avoid_print
      print('LATENCY_AGREE,$l');
    }
    // ignore: avoid_print
    print('LATENCY_DONE photos=${photos.length} rounds=$rounds native_threads=${native.threads} '
        'native_failures=${NativePixels.failures}');
    expect(NativePixels.failures, 0, reason: '${NativePixels.lastFailure}');
  }, timeout: const Timeout(Duration(minutes: 90)));
}
