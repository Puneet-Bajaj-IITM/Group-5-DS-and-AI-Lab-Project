import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'golden_loader.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:serpentguard/inference/bundle.dart';
import 'package:serpentguard/inference/image_ops.dart';
import 'package:serpentguard/inference/native_pixels.dart';
import 'package:serpentguard/inference/pipeline.dart';

/// The M5 report's phone numbers (section 7.3), on the device it runs on:
/// time per photo through the whole photo path with and without the mirror
/// pass, each stage's time, and the process's peak memory (VmHWM).
///
/// It prints the SHA-256 of every model it ran, so a number can always be
/// traced to its files: only figures from the frozen M5 files (pipeline.json
/// `model_sha256`, plus the M5_KD classifier) may go in the report. Speed and
/// memory depend on the architecture, not the weights, but say which files
/// were timed.
///
/// Run: `flutter test integration_test/photo_timing_test.dart -d DEVICE`
/// (use a release-like device build for report numbers: `--profile` is not
/// supported by integration tests, so note that the figures are from a debug
/// test build; the models run in native ONNX Runtime either way).
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  const photosPerRun = 10;
  const warmUp = 2;

  int? peakKb() {
    try {
      final line = File('/proc/self/status').readAsLinesSync().firstWhere((l) => l.startsWith('VmHWM:'));
      return int.parse(RegExp(r'(\d+)').firstMatch(line)!.group(1)!);
    } catch (_) {
      return null; // not Linux/Android
    }
  }

  testWidgets('time per photo with and without the mirror pass, and peak memory', (tester) async {
    final (settings, tables) = await SnakePipeline.loadConfig();
    final report = StringBuffer();

    report.writeln('models:');
    for (final f in modelFiles) {
      final data = await rootBundle.load('$modelAssetDir/$f');
      final digest = sha256.convert(data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes)).toString();
      final pinned = settings.modelSha256[f];
      final note = pinned == null ? 'not pinned' : (pinned == digest ? 'matches pipeline.json' : 'DIFFERS from pipeline.json');
      report.writeln('  $f ${data.lengthInBytes} bytes sha256 $digest ($note)');
    }

    // The same settings with the mirror pass off.
    final raw = jsonDecode(jsonEncode(settings.raw)) as Map<String, dynamic>;
    (raw['classifier'] as Map<String, dynamic>)['flip_tta'] = false;
    final noMirror = PipelineSettings(raw);

    final photos = [
      for (final asset in ['assets/images/splash_poster.jpg', 'assets/images/app_logo.png'])
        (asset, await SnakePipeline.decode(Uint8List.sublistView(await rootBundle.load(asset)))),
    ];
    final beforeKb = peakKb();

    for (final (label, s) in [('with mirror pass', settings), ('without mirror pass', noMirror)]) {
      final pipeline = await SnakePipeline.load(s, tables);
      try {
        for (final (asset, rgb) in photos) {
          for (var i = 0; i < warmUp; i++) {
            await pipeline.run(rgb);
          }
          final totals = <int>[];
          final stages = <String, List<int>>{};
          var snake = false;
          for (var i = 0; i < photosPerRun; i++) {
            final clock = Stopwatch()..start();
            final r = await pipeline.run(rgb);
            totals.add(clock.elapsedMilliseconds);
            snake = r.gate.snake;
            for (final e in r.timingsMs.entries) {
              (stages[e.key] ??= []).add(e.value);
            }
          }
          int median(List<int> v) => (List.of(v)..sort())[v.length ~/ 2];
          report.writeln('$label, $asset (${rgb.width}x${rgb.height}, snake: $snake): '
              'median ${median(totals)} ms, min ${totals.reduce((a, b) => a < b ? a : b)} ms over $photosPerRun; '
              'stages ${{for (final e in stages.entries) e.key: median(e.value)}}');
        }
      } finally {
        await pipeline.close();
      }
    }
    final afterKb = peakKb();
    report.writeln('peak memory (VmHWM): before models ${beforeKb ?? '?'} kB, after both runs ${afterKb ?? '?'} kB');
    // One line per print: Android's log cuts long messages.
    for (final line in report.toString().trimRight().split(String.fromCharCode(10))) {
      // ignore: avoid_print
      print(line);
    }
    expect(afterKb == null || afterKb > 0, isTrue);
  });

  testWidgets('photo pixel work: native C against Dart, per stage, same run', (tester) async {
    // The F2 before/after table. Each round runs the Dart code, then the native code, on the same input,
    // so both share the phone's thermal state; the table shows the median and p90 of [rounds] rounds.
    //   flutter test integration_test/photo_timing_test.dart -d DEVICE \
    //     --dart-define=GOLDEN_PHOTOS_FILE=/data/local/tmp/golden_photos.json   (optional: a real snake photo)
    // Use a PROFILE-like device state for report numbers (charged, battery saver off, cool phone).
    const rounds = int.fromEnvironment('ROUNDS', defaultValue: 11);
    final native = nativePixels();
    expect(native, isNotNull, reason: 'libsg_pixels.so did not load: ${NativePixels.unavailableReason}');
    final (settings, tables) = await SnakePipeline.loadConfig();

    // The base photo: the first golden snake photo when the spec is given, else the app's poster.
    RgbImage base = await SnakePipeline.decode(Uint8List.sublistView(await rootBundle.load('assets/images/splash_poster.jpg')));
    String baseName = 'splash_poster.jpg';
    final golden = await loadGoldenPhotos();
    if (golden.isNotEmpty) {
      base = await SnakePipeline.decode(golden.first.bytes);
      baseName = 'golden ${golden.first.id}';
    }
    RgbImage scaled(int w, int h) => resizeLinear(base, w, h);

    int pct(List<int> v, double p) => (List.of(v)..sort())[((v.length - 1) * p).round()];
    final lines = <String>[];
    lines.add('PHOTO PIXEL TIMING (native C vs Dart), base photo $baseName ${base.width}x${base.height}, $rounds rounds, '
        'native threads ${native!.threads}, models: ${await SnakePipeline.modelsBundled()}');
    lines.add('| size | stage | Dart median ms | Dart p90 | native median ms | native p90 | speed-up (median) |');
    lines.add('|---|---|---|---|---|---|---|');
    final csv = <String>['size,stage,impl,round,ms'];

    void row(String size, String stage, List<int> dart, List<int> nat) {
      for (var i = 0; i < dart.length; i++) {
        csv.add('$size,$stage,dart,$i,${dart[i]}');
        csv.add('$size,$stage,native,$i,${nat[i]}');
      }
      final dm = pct(dart, 0.5), nm = pct(nat, 0.5);
      lines.add('| $size | $stage | $dm | ${pct(dart, 0.9)} | $nm | ${pct(nat, 0.9)} | ${nm == 0 ? 'n/a' : (dm / nm).toStringAsFixed(1)}x |');
    }

    int time(void Function() f) {
      final c = Stopwatch()..start();
      f();
      return c.elapsedMilliseconds;
    }

    final probability = Float32List(320 * 320);
    for (var y = 60; y < 260; y++) {
      for (var x = 40; x < 280; x++) {
        probability[y * 320 + x] = 0.9;
      }
    }

    for (final (w, h) in [(1600, 2133), (720, 1280), (128, 128)]) {
      final size = '${w}x$h';
      final img = scaled(w, h);
      // warm up both
      for (var i = 0; i < 2; i++) {
        fixExposureDart(img, 1000, 2000, settings.claheClip, settings.claheTiles);
        fixExposure(img, 1000, 2000, settings.claheClip, settings.claheTiles);
      }
      final dFix = <int>[], nFix = <int>[], dPrep = <int>[], nPrep = <int>[], dGate = <int>[], nGate = <int>[];
      final fixed = fixExposureDart(img, 1000, 2000, settings.claheClip, settings.claheTiles); // forced: the stage always runs
      for (var r = 0; r < rounds; r++) {
        // the exposure fix (forced, so the photo is always corrected)
        dFix.add(time(() => fixExposureDart(img, 1000, 2000, settings.claheClip, settings.claheTiles)));
        nFix.add(time(() => fixExposure(img, 1000, 2000, settings.claheClip, settings.claheTiles)));
        // the model inputs of the first step (detector, U-Net and snake check inputs)
        dPrep.add(time(() {
          detectorInputDart(fixed, settings.inputSize, settings.detectorPad);
          letterboxInputDart(fixed, settings.inputSize, settings.padRgb, settings.mean, settings.std, settings.scale);
          letterboxInputDart(fixed, settings.snakeCheck!.inputSize, settings.padRgb, settings.mean, settings.std, settings.scale);
        }));
        nPrep.add(time(() {
          detectorInput(fixed, settings.inputSize, settings.detectorPad);
          letterboxInput(fixed, settings.inputSize, settings.padRgb, settings.mean, settings.std, settings.scale);
          letterboxInput(fixed, settings.snakeCheck!.inputSize, settings.padRgb, settings.mean, settings.std, settings.scale);
        }));
        // the crop stage: mask, cleanup, window, crop inputs with mirror
        dGate.add(time(() => afterGateDart(fixed, probability, 0.5, settings)));
        nGate.add(time(() => afterGate(fixed, probability, 0.5, settings)));
      }
      row(size, 'exposure fix', dFix, nFix);
      row(size, 'first-step model inputs', dPrep, nPrep);
      row(size, 'crop stage (afterGate)', dGate, nGate);
      row(size, 'pixel work total', [for (var i = 0; i < rounds; i++) dFix[i] + dPrep[i] + dGate[i]], [for (var i = 0; i < rounds; i++) nFix[i] + nPrep[i] + nGate[i]]);
    }

    // Through the whole pipeline (with the models): its own 'exposure' and 'crop' stage times, native off then on, alternating.
    if (await SnakePipeline.modelsBundled()) {
      final pipeline = await SnakePipeline.load(settings, tables);
      try {
        for (final (w, h) in [(1600, 2133), (720, 1280), (128, 128)]) {
          final size = '${w}x$h';
          final img = scaled(w, h);
          for (var i = 0; i < 2; i++) {
            native.enabled = false;
            await pipeline.run(img);
            native.enabled = true;
            await pipeline.run(img);
          }
          final dart = <String, List<int>>{}, nat = <String, List<int>>{};
          for (var r = 0; r < rounds; r++) {
            native.enabled = false;
            final a = await pipeline.run(img);
            native.enabled = true;
            final b = await pipeline.run(img);
            for (final e in a.timingsMs.entries) {
              (dart[e.key] ??= []).add(e.value);
            }
            (dart['TOTAL'] ??= []).add(a.totalMs);
            for (final e in b.timingsMs.entries) {
              (nat[e.key] ??= []).add(e.value);
            }
            (nat['TOTAL'] ??= []).add(b.totalMs);
          }
          for (final stage in ['exposure', 'crop', 'TOTAL']) {
            if (dart[stage] != null && nat[stage] != null) row(size, 'pipeline: $stage', dart[stage]!, nat[stage]!);
          }
        }
      } finally {
        native.enabled = true;
        await pipeline.close();
      }
    }
    for (final l in lines) {
      // ignore: avoid_print
      print(l);
    }
    for (final l in csv) {
      // ignore: avoid_print
      print('TIMING_CSV,$l');
    }
  }, timeout: const Timeout(Duration(minutes: 60)));
}
