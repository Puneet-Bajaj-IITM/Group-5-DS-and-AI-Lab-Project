import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'golden_loader.dart';
import 'package:serpentguard/inference/bundle.dart';
import 'package:serpentguard/inference/image_ops.dart';
import 'package:serpentguard/inference/native_pixels.dart';
import 'package:serpentguard/inference/pipeline.dart';

/// The native pixel code (android/app/src/main/cpp/sg_pixels.c) against the Dart
/// code it ports: every function must give the same BYTES (floats compared by
/// bit pattern), on random images of many sizes, on the golden photos and the
/// app's own photos, with 1, 3 and 4 native threads.
///
/// Run: `flutter test integration_test/native_exact_test.dart -d DEVICE`
/// For the golden photos too (needs internet; same file as golden_photos_test):
///   adb push test/golden/golden_photos.json /data/local/tmp/golden_photos.json
///   python3 tool/m6/fetch_golden_photos.py; adb push build/golden_photos /data/local/tmp/golden_photos   (offline phone)
///   flutter test integration_test/native_exact_test.dart -d DEVICE \
///     --dart-define=GOLDEN_PHOTOS_FILE=/data/local/tmp/golden_photos.json \n///     --dart-define=GOLDEN_PHOTO_DIR=/data/local/tmp/golden_photos
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('native pixel code is byte-identical to the Dart code', (tester) async {
    final n = nativePixels();
    expect(n, isNotNull, reason: 'libsg_pixels.so did not load: ${NativePixels.unavailableReason}');
    final native = n!;
    final (settings, _) = await SnakePipeline.loadConfig();
    final t = _Tally();
    final rnd = math.Random(20261212);

    // The photos: the golden photos when the spec file is given, plus the app's own images.
    final photos = <String, RgbImage>{};
    for (final asset in ['assets/images/splash_poster.jpg', 'assets/images/app_logo.png']) {
      photos[asset] = await SnakePipeline.decode(Uint8List.sublistView(await rootBundle.load(asset)));
    }
    for (final g in await loadGoldenPhotos()) {
      photos['golden ${g.id}'] = await SnakePipeline.decode(g.bytes);
    }
    // ignore: avoid_print
    print('native library version ${native.version}, threads ${native.threads}, photos ${photos.length}: '
        '${[for (final e in photos.entries) '${e.key} ${e.value.width}x${e.value.height}'].join(', ')}');

    for (final threads in [4, 1, 3]) {
      native.threads = threads;
      final tag = 'threads=$threads';
      // The first pass is the full one; the later passes repeat the parts that depend on threading.
      final full = threads == 4;

      // ---------------------------------------------------------------- exposure
      final exposureSizes = full
          ? [(8, 8), (9, 7), (33, 17), (64, 64), (100, 75), (127, 129), (255, 256), (320, 240), (641, 479), (800, 600), (720, 1280)]
          : [(33, 17), (127, 129), (320, 240), (641, 479)];
      for (final (w, h) in exposureSizes) {
        for (final kind in _imageKinds) {
          final img = _randomImage(rnd, w, h, kind);
          for (final (tx, ty, clip) in [(8, 8, 2.0), if (full) (4, 6, 4.0)]) {
            final label = '$tag ${w}x$h $kind tiles $tx x $ty';
            final dart = fixExposureDart(img, 60, 200, clip, (tx, ty));
            final nat = native.fixExposure(img.data, w, h, 60, 200, clip, tx, ty);
            t.compareBytes('fixExposure', label, dart.data, nat ?? img.data);
            t.check('fixExposure', label, (nat == null) == identical(dart, img), 'fixed/not-fixed differs');
          }
          if (full) {
            final (dl, da, db) = rgbToLab(img);
            final (nl, na, nb) = native.rgbToLab(img.data, w, h);
            t.compareBytes('rgbToLab', '${w}x$h $kind L', dl, nl);
            t.compareBytes('rgbToLab', '${w}x$h $kind a', da, na);
            t.compareBytes('rgbToLab', '${w}x$h $kind b', db, nb);
            t.compareBytes('clahe', '${w}x$h $kind', clahe(dl, w, h, 2.0, (8, 8)), native.clahe(dl, w, h, 2.0, 8, 8));
            t.compareBytes('labToRgb', '${w}x$h $kind', labToRgb(w, h, dl, da, db).data, native.labToRgb(w, h, dl, da, db));
          }
        }
      }
      // Every L, a, b value through the inverse (labToRgb is a pure table walk): a 256 x 256 sweep.
      if (full) {
        for (var a = 0; a < 256; a += 5) {
          final l = Uint8List(65536), aa = Uint8List(65536), bb = Uint8List(65536);
          for (var i = 0; i < 65536; i++) {
            l[i] = i >> 8;
            aa[i] = a;
            bb[i] = i & 255;
          }
          t.compareBytes('labToRgb sweep', 'a=$a', labToRgb(256, 256, l, aa, bb).data, native.labToRgb(256, 256, l, aa, bb));
        }
        // Every RGB colour on a stride (the Dart version is slow): 256^3 / 97.
        final rgb = Uint8List(3 * 173013);
        for (var i = 0, c = 0; c < 256 * 256 * 256 && i < rgb.length; c += 97, i += 3) {
          rgb[i] = c >> 16;
          rgb[i + 1] = (c >> 8) & 255;
          rgb[i + 2] = c & 255;
        }
        final im = RgbImage(173013, 1, rgb);
        final (dl, da, db) = rgbToLab(im);
        final (nl, na, nb) = native.rgbToLab(rgb, im.width, im.height);
        t.compareBytes('rgbToLab sweep', 'every 97th colour L', dl, nl);
        t.compareBytes('rgbToLab sweep', 'every 97th colour a', da, na);
        t.compareBytes('rgbToLab sweep', 'every 97th colour b', db, nb);
      }

      // ---------------------------------------------------------------- resize
      if (full) {
        final pairs = <((int, int), (int, int))>[
          ((100, 80), (100, 80)),
          ((100, 80), (50, 40)), // 2x: block average
          ((120, 90), (40, 30)), // 3x
          ((200, 100), (50, 25)), // 4x
          ((500, 400), (100, 80)), // 5x
          ((640, 480), (320, 240)),
          ((101, 77), (33, 29)), // area weights
          ((1600, 2133), (240, 320)),
          ((721, 1281), (180, 320)),
          ((333, 250), (320, 240)),
          ((640, 480), (257, 193)),
          ((300, 5), (150, 3)),
          ((5, 300), (3, 150)),
          ((64, 64), (200, 150)), // up: linear
          ((50, 40), (320, 256)),
          ((100, 100), (100, 37)), // mixed: shrink one way only
          ((100, 100), (180, 40)), // mixed: grow x, shrink y
          ((1, 1), (7, 5)),
          ((2, 2), (5, 3)),
          ((90, 60), (1, 1)),
        ];
        for (final ((sw, sh), (w, h)) in pairs) {
          final img = _randomImage(rnd, sw, sh, 'noise');
          final img2 = _randomImage(rnd, sw, sh, 'smooth');
          for (final i in [img, img2]) {
            t.compareBytes('resizeArea', '${sw}x$sh -> ${w}x$h', resizeArea(i, w, h).data, native.resizeArea(i.data, sw, sh, w, h));
            t.compareBytes('resizeLinear', '${sw}x$sh -> ${w}x$h', resizeLinear(i, w, h).data, native.resizeLinear(i.data, sw, sh, w, h));
          }
          final f = Float32List(sw * sh);
          for (var k = 0; k < f.length; k++) {
            f[k] = rnd.nextDouble();
          }
          t.compareFloats('resizeLinearFloat', '${sw}x$sh -> ${w}x$h', resizeLinearFloat(f, sw, sh, w, h), native.resizeLinearFloat(f, sw, sh, w, h));
        }
      }

      // ---------------------------------------------------------------- model inputs
      final inputSizes = full
          ? [(64, 64), (100, 40), (40, 100), (320, 320), (640, 480), (480, 640), (721, 1281), (1600, 2133), (130, 128), (257, 3)]
          : [(100, 40), (640, 480), (721, 1281)];
      for (final (w, h) in inputSizes) {
        final img = _randomImage(rnd, w, h, 'smooth');
        for (final size in [320, 256]) {
          final label = '$tag ${w}x$h size $size';
          t.compareBytes('letterbox', label, letterbox(img, size, settings.padRgb).data,
              native.letterbox(img.data, w, h, size, settings.padRgb));
          t.compareFloats('letterboxInput', label, letterboxInputDart(img, size, settings.padRgb, settings.mean, settings.std, settings.scale),
              native.letterboxInput(img.data, w, h, size, settings.padRgb, settings.mean, settings.std, settings.scale));
        }
        final canvas = letterbox(img, 320, settings.padRgb);
        t.compareFloats('normalise', '$tag ${w}x$h', normalise(canvas, settings.mean, settings.std, settings.scale),
            native.normalise(canvas.data, 320, 320, settings.mean, settings.std, settings.scale));
        t.compareFloats('detectorInput', '$tag ${w}x$h', detectorInputDart(img, 320, settings.detectorPad),
            native.detectorInput(img.data, w, h, 320, settings.detectorPad));
      }

      // ---------------------------------------------------------------- mask
      final maskSizes = full
          ? [(37, 23), (64, 64), (120, 90), (300, 200), (200, 300), (641, 479), (1600, 2133)]
          : [(120, 90), (641, 479)];
      for (final (w, h) in maskSizes) {
        final probability = _probability(rnd, 320);
        final label = '$tag ${w}x$h';
        final (nmask, ones) = native.unletterboxMask(probability, h, w, 320, 0.5);
        final dmask = unletterboxMask(probability, h, w, 320, 0.5);
        t.compareBytes('unletterboxMask', label, dmask, nmask);
        t.check('unletterboxMask', label, ones == dmask.fold<int>(0, (a, b) => a + b), 'ones count differs');
        // the float plane before the threshold
        final (nw, nh) = placedSize(h, w, 320);
        final top = (320 - nh) ~/ 2, left = (320 - nw) ~/ 2;
        final window = Float32List(nw * nh);
        for (var y = 0; y < nh; y++) {
          window.setRange(y * nw, (y + 1) * nw, probability, (top + y) * 320 + left);
        }
        t.compareFloats('unletterboxPlane', label, resizeLinearFloat(window, nw, nh, w, h), native.unletterboxPlane(probability, h, w, 320));
      }
      final cleanSizes = full ? [(37, 23), (64, 64), (120, 90), (300, 200), (641, 479), (1600, 2133)] : [(120, 90), (641, 479)];
      for (final (w, h) in cleanSizes) {
        for (var kind = 0; kind < (full ? 6 : 3); kind++) {
          final mask = _randomMask(rnd, w, h, kind);
          final label = '$tag ${w}x$h kind $kind';
          for (final dilate in [true, false]) {
            if (!full && !dilate) continue;
            if (w * h > 1000000) continue; // the Dart morph is slow on photo-sized masks; cleanMask covers it
            t.compareBytes('morph ${dilate ? 'dilate' : 'erode'}', label, morph(mask, w, h, dilate: dilate), native.morph(mask, w, h, dilate: dilate));
          }
          for (final conn in [8, 4]) {
            if (!full && conn == 4) continue;
            if (w * h <= 300000) {
              final (dl, da) = connectedComponents(mask, w, h, connectivity: conn);
              final (nl, na) = native.connectedComponents(mask, w, h, connectivity: conn);
              t.check('connectedComponents', '$label conn $conn',
                  _listEq(dl, nl) && _listEq(da, na), 'labels or areas differ');
            }
            for (final (a, b, c) in [(0.015, 0.12, 0.008), (0.0, 0.0, 0.0), (0.2, 0.5, 0.05)]) {
              final dm = cleanMask(mask, w, h, connectivity: conn, minLargestShare: a, keepShareOfLargest: b, keepShareOfPhoto: c);
              final nm = native.cleanMask(mask, w, h, connectivity: conn, minLargestShare: a, keepShareOfLargest: b, keepShareOfPhoto: c);
              t.check('cleanMask', '$label conn $conn $a/$b/$c', (dm == null) == (nm == null), 'null-ness differs');
              if (dm != null && nm != null) t.compareBytes('cleanMask', '$label conn $conn $a/$b/$c', dm, nm);
              for (final pad in [0.06, 0.0, 0.3]) {
                final src = dm ?? mask;
                final dw = cropWindow(src, h, w, pad), nwin = native.cropWindow(src, h, w, pad);
                t.check('cropWindow', '$label pad $pad', dw == nwin, '$dw != $nwin');
              }
            }
          }
        }
      }
      final empty = Uint8List(50 * 40);
      t.check('cropWindow', 'empty', cropWindow(empty, 40, 50, 0.06) == native.cropWindow(empty, 40, 50, 0.06), 'empty mask');
      final thin = Uint8List(50 * 40)..fillRange(5 * 50 + 3, 5 * 50 + 30, 1);
      t.check('cropWindow', 'one row', cropWindow(thin, 40, 50, 0.06) == native.cropWindow(thin, 40, 50, 0.06), 'one row');

      // ---------------------------------------------------------------- crop pieces
      for (final (w, h) in full ? [(10, 10), (64, 48), (301, 200), (800, 600)] : [(301, 200)]) {
        final img = _randomImage(rnd, w, h, 'noise');
        final top = rnd.nextInt(h ~/ 3), left = rnd.nextInt(w ~/ 3);
        final bottom = h - rnd.nextInt(h ~/ 3), right = w - rnd.nextInt(w ~/ 3);
        t.compareBytes('crop', '$tag ${w}x$h', img.crop(top, bottom, left, right).data, native.crop(img.data, w, h, top, bottom, left, right));
        t.compareBytes('mirror', '$tag ${w}x$h', img.mirrored().data, native.mirror(img.data, w, h));
        final f = Float32List(3 * 320 * 320);
        for (var k = 0; k < f.length; k++) {
          f[k] = (rnd.nextDouble() - 0.5) * 4;
        }
        var sum = 0.0, sq = 0.0;
        for (final v in f) {
          sum += v;
          sq += v * v;
        }
        final mean = sum / f.length;
        final std = math.sqrt((sq / f.length - mean * mean).clamp(0, double.infinity).toDouble());
        final (nm, ns) = native.meanStd(f);
        t.check('meanStd', tag, mean == nm && std == ns, '($mean, $std) != ($nm, $ns)');
      }

      // ---------------------------------------------------------------- crop inputs and afterGate (whole steps)
      final gateSizes = full ? [(64, 48), (320, 240), (641, 479), (721, 1281)] : [(320, 240), (721, 1281)];
      final m4 = PipelineSettings((jsonDecode(jsonEncode(settings.raw)) as Map<String, dynamic>)
        ..['gate'] = {
          'rule': 'both',
          'thresholds': {'box_conf': 0.00499307457357645, 'mask_area': 4.8e-05},
        });
      for (final (w, h) in gateSizes) {
        final img = _randomImage(rnd, w, h, 'smooth');
        final windows = <(int, int, int, int)?>[null, (h ~/ 5, h - h ~/ 6, w ~/ 7, w - w ~/ 4), (0, h, 0, w)];
        for (final win in windows) {
          for (final (check, mirror) in [(true, true), (false, false), (true, false), (false, true)]) {
            final label = '$tag ${w}x$h window $win check $check mirror $mirror';
            final d = cropInputsDart(img, win, settings, snakeCheck: check, mirror: mirror);
            final nn = cropInputs(img, win, settings, snakeCheck: check, mirror: mirror, withStats: true);
            t.compareFloats('cropInputs main', label, d.classifierInput, nn.classifierInput);
            t.check('cropInputs mirror', label, (d.mirroredInput == null) == (nn.mirroredInput == null), 'null-ness');
            if (d.mirroredInput != null) t.compareFloats('cropInputs mirror', label, d.mirroredInput!, nn.mirroredInput!);
            t.check('cropInputs check', label, (d.snakeCheckInput == null) == (nn.snakeCheckInput == null), 'null-ness');
            if (d.snakeCheckInput != null) t.compareFloats('cropInputs check', label, d.snakeCheckInput!, nn.snakeCheckInput!);
          }
        }
        // afterGate: the snake-check settings (the app's) and the M4 gate, with other boxes
        final others = [
          PixelBox(w * 0.1, h * 0.1, w * 0.4, h * 0.5),
          PixelBox(w * 0.5, h * 0.4, w * 0.9, h * 0.95),
          const PixelBox(0, 0, 1.5, 1.5), // too small to crop
        ];
        for (var round = 0; round < (full ? 4 : 2); round++) {
          final probability = round == 3 ? Float32List(320 * 320) : _probability(rnd, 320, scale: round == 2 ? 0.02 : 1);
          for (final (name, s) in [('snake check', settings), ('M4 gate', m4)]) {
            for (final conf in [null, 0.5, 0.001]) {
              final label = '$tag ${w}x$h $name round $round conf $conf';
              final d = afterGateDart(img, probability, conf, s, others: others);
              final nn = afterGate(img, probability, conf, s, others: others);
              t.compareAfterGate(label, d, nn);
            }
          }
        }
      }

      // ---------------------------------------------------------------- the photos
      for (final e in photos.entries) {
        final img = e.value;
        final label = '$tag ${e.key} ${img.width}x${img.height}';
        // the exposure fix on a real photo, and forced on both sides of its range
        final fixed = fixExposureDart(img, settings.exposureBelow, settings.exposureAbove, settings.claheClip, settings.claheTiles);
        final nfix = native.fixExposure(img.data, img.width, img.height, settings.exposureBelow, settings.exposureAbove, settings.claheClip,
            settings.claheTiles.$1, settings.claheTiles.$2);
        t.compareBytes('fixExposure photo', label, fixed.data, nfix ?? img.data);
        t.check('fixExposure photo', label, (nfix == null) == identical(fixed, img), 'fixed/not-fixed differs');
        final forced = fixExposureDart(img, 1000, 2000, settings.claheClip, settings.claheTiles); // mean < 1000: always fixes
        final nforced = native.fixExposure(img.data, img.width, img.height, 1000, 2000, settings.claheClip, settings.claheTiles.$1, settings.claheTiles.$2);
        t.compareBytes('fixExposure photo (forced)', label, forced.data, nforced!);
        for (final src in [fixed, forced]) {
          for (final size in [settings.inputSize, settings.snakeCheck?.inputSize ?? 256]) {
            t.compareFloats('letterboxInput photo', '$label size $size', letterboxInputDart(src, size, settings.padRgb, settings.mean, settings.std, settings.scale),
                native.letterboxInput(src.data, src.width, src.height, size, settings.padRgb, settings.mean, settings.std, settings.scale));
          }
          t.compareFloats('detectorInput photo', label, detectorInputDart(src, settings.inputSize, settings.detectorPad),
              native.detectorInput(src.data, src.width, src.height, settings.inputSize, settings.detectorPad));
        }
        final probability = _probability(rnd, 320);
        final box = PixelBox(img.width * 0.2, img.height * 0.3, img.width * 0.7, img.height * 0.8);
        for (final conf in [0.5, null]) {
          t.compareAfterGate('afterGate photo conf $conf $label', afterGateDart(fixed, probability, conf, settings, others: [box]),
              afterGate(fixed, probability, conf, settings, others: [box]));
        }
        t.compareAfterGate('afterGate photo (M4 gate) $label', afterGateDart(fixed, probability, 0.5, m4, others: [box]),
            afterGate(fixed, probability, 0.5, m4, others: [box]));
        t.compareAfterGate('boxCrops photo $label', _boxCropsWith(false, fixed, box, settings, [box]), _boxCropsWith(true, fixed, box, settings, [box]));
      }
    }
    native.threads = 0;

    // ------------------------------------------------------------------ the whole pipeline, native on and off
    if (await SnakePipeline.modelsBundled()) {
      final (s, tables) = await SnakePipeline.loadConfig();
      final pipeline = await SnakePipeline.load(s, tables);
      try {
        for (final e in photos.entries) {
          native.enabled = false;
          final a = await pipeline.run(e.value);
          native.enabled = true;
          final b = await pipeline.run(e.value);
          t.comparePipeline(e.key, a, b);
        }
      } finally {
        native.enabled = true;
        await pipeline.close();
      }
    } else {
      // ignore: avoid_print
      print('models not bundled: whole-pipeline comparison skipped');
    }

    t.report(photos.length);
    expect(NativePixels.failures, 0, reason: 'a native call failed and the Dart fallback ran: ${NativePixels.lastFailure}');
    expect(t.mismatches, isEmpty, reason: t.mismatches.take(20).join('\n'));
  }, timeout: const Timeout(Duration(minutes: 60)));
}

AfterGate _boxCropsWith(bool useNative, RgbImage rgb, PixelBox box, PipelineSettings s, List<PixelBox> others) {
  final n = nativePixels()!;
  final was = n.enabled;
  n.enabled = useNative;
  try {
    return boxCrops(rgb, box, s, others: others);
  } finally {
    n.enabled = was;
  }
}

const _imageKinds = ['noise', 'smooth', 'dark', 'bright', 'mid'];

RgbImage _randomImage(math.Random r, int w, int h, String kind) {
  final d = Uint8List(w * h * 3);
  switch (kind) {
    case 'noise':
      for (var i = 0; i < d.length; i++) {
        d[i] = r.nextInt(256);
      }
    case 'smooth':
      final fx = 2 + r.nextInt(5), fy = 2 + r.nextInt(5);
      for (var y = 0; y < h; y++) {
        for (var x = 0; x < w; x++) {
          for (var c = 0; c < 3; c++) {
            final v = 128 + 100 * math.sin((x * fx + c * 40) / (w + 1) * 6.28) * math.cos((y * fy) / (h + 1) * 6.28) + r.nextInt(24) - 12;
            d[(y * w + x) * 3 + c] = v.round().clamp(0, 255);
          }
        }
      }
    case 'dark':
      for (var i = 0; i < d.length; i++) {
        d[i] = r.nextInt(50);
      }
    case 'bright':
      for (var i = 0; i < d.length; i++) {
        d[i] = 205 + r.nextInt(51);
      }
    default:
      for (var i = 0; i < d.length; i++) {
        d[i] = 80 + r.nextInt(100);
      }
  }
  return RgbImage(w, h, d);
}

/// A U-Net-like probability map: a few soft blobs.
Float32List _probability(math.Random r, int size, {double scale = 1}) {
  final out = Float32List(size * size);
  final blobs = 1 + r.nextInt(3);
  for (var b = 0; b < blobs; b++) {
    final cx = r.nextDouble() * size, cy = r.nextDouble() * size, rx = (10 + r.nextDouble() * 60) * scale + 1, ry = (10 + r.nextDouble() * 60) * scale + 1;
    for (var y = 0; y < size; y++) {
      for (var x = 0; x < size; x++) {
        final dx = (x - cx) / rx, dy = (y - cy) / ry;
        final v = math.exp(-(dx * dx + dy * dy));
        if (v > out[y * size + x]) out[y * size + x] = v;
      }
    }
  }
  for (var i = 0; i < out.length; i++) {
    out[i] = (out[i] + (r.nextDouble() - 0.5) * 0.04).clamp(0, 1).toDouble();
  }
  return out;
}

Uint8List _randomMask(math.Random r, int w, int h, int kind) {
  final m = Uint8List(w * h);
  switch (kind) {
    case 0: // noise
      for (var i = 0; i < m.length; i++) {
        m[i] = r.nextInt(2);
      }
    case 1: // rectangles
      for (var k = 0; k < 4; k++) {
        final x0 = r.nextInt(w), y0 = r.nextInt(h), x1 = math.min(w, x0 + 1 + r.nextInt(w ~/ 2 + 1)), y1 = math.min(h, y0 + 1 + r.nextInt(h ~/ 2 + 1));
        for (var y = y0; y < y1; y++) {
          for (var x = x0; x < x1; x++) {
            m[y * w + x] = 1;
          }
        }
      }
    case 2: // an ellipse with holes
      for (var y = 0; y < h; y++) {
        for (var x = 0; x < w; x++) {
          final dx = (x - w / 2) / (w / 3), dy = (y - h / 2) / (h / 3);
          if (dx * dx + dy * dy < 1 && r.nextInt(12) != 0) m[y * w + x] = 1;
        }
      }
    case 3: // sparse specks
      for (var i = 0; i < m.length; i++) {
        m[i] = r.nextInt(40) == 0 ? 1 : 0;
      }
    case 4: // a big blob with a one-pixel gap and a small far part
      for (var y = h ~/ 4; y < 3 * h ~/ 4; y++) {
        for (var x = w ~/ 5; x < 4 * w ~/ 5; x++) {
          if (x != w ~/ 2) m[y * w + x] = 1;
        }
      }
      if (w > 8 && h > 8) m[2 * w + 2] = 1;
    default: // diagonal lines (8- versus 4-connectivity)
      for (var i = 0; i < math.min(w, h); i += 2) {
        m[i * w + i] = 1;
        if (i + 1 < math.min(w, h)) m[(i + 1) * w + i] = 1;
      }
  }
  return m;
}

bool _listEq(List<int> a, List<int> b) {
  if (a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

class _Tally {
  final counts = <String, int>{};
  final mismatches = <String>[];
  var comparisons = 0;

  void _note(String fn) {
    counts[fn] = (counts[fn] ?? 0) + 1;
    comparisons++;
  }

  void check(String fn, String label, bool ok, String why) {
    _note(fn);
    if (!ok) mismatches.add('$fn [$label]: $why');
  }

  void compareBytes(String fn, String label, Uint8List a, Uint8List b) {
    _note(fn);
    if (a.length != b.length) {
      mismatches.add('$fn [$label]: length ${a.length} != ${b.length}');
      return;
    }
    for (var i = 0; i < a.length; i++) {
      if (a[i] != b[i]) {
        mismatches.add('$fn [$label]: first difference at byte $i: dart ${a[i]} native ${b[i]}');
        return;
      }
    }
  }

  void compareFloats(String fn, String label, Float32List a, Float32List b) {
    _note(fn);
    if (a.length != b.length) {
      mismatches.add('$fn [$label]: length ${a.length} != ${b.length}');
      return;
    }
    final x = a.buffer.asUint32List(a.offsetInBytes, a.length), y = b.buffer.asUint32List(b.offsetInBytes, b.length);
    for (var i = 0; i < x.length; i++) {
      if (x[i] != y[i]) {
        mismatches.add('$fn [$label]: first difference at float $i: dart ${a[i]} native ${b[i]}');
        return;
      }
    }
  }

  void compareCrop(String label, CropInputs? a, CropInputs? b) {
    if (a == null || b == null) {
      check('afterGate others', label, a == null && b == null, 'null-ness');
      return;
    }
    compareFloats('afterGate others', label, a.classifierInput, b.classifierInput);
    check('afterGate others', label, (a.mirroredInput == null) == (b.mirroredInput == null), 'mirror null-ness');
    if (a.mirroredInput != null) compareFloats('afterGate others', label, a.mirroredInput!, b.mirroredInput!);
    check('afterGate others', label, (a.snakeCheckInput == null) == (b.snakeCheckInput == null), 'check null-ness');
    if (a.snakeCheckInput != null) compareFloats('afterGate others', label, a.snakeCheckInput!, b.snakeCheckInput!);
  }

  void compareAfterGate(String label, AfterGate d, AfterGate nn) {
    check('afterGate', label, d.snake == nn.snake, 'snake ${d.snake} != ${nn.snake}');
    check('afterGate', label, d.area == nn.area, 'area ${d.area} != ${nn.area}');
    check('afterGate', label, d.window == nn.window, 'window ${d.window} != ${nn.window}');
    check('afterGate', label, d.mean == nn.mean && d.std == nn.std, 'mean/std (${d.mean}, ${d.std}) != (${nn.mean}, ${nn.std})');
    check('afterGate', label, (d.classifierInput == null) == (nn.classifierInput == null), 'input null-ness');
    if (d.classifierInput != null && nn.classifierInput != null) compareFloats('afterGate', label, d.classifierInput!, nn.classifierInput!);
    check('afterGate', label, (d.mirroredInput == null) == (nn.mirroredInput == null), 'mirror null-ness');
    if (d.mirroredInput != null && nn.mirroredInput != null) compareFloats('afterGate', label, d.mirroredInput!, nn.mirroredInput!);
    check('afterGate', label, d.others.length == nn.others.length, 'others length');
    for (var i = 0; i < d.others.length && i < nn.others.length; i++) {
      compareCrop('$label other $i', d.others[i], nn.others[i]);
    }
  }

  void comparePipeline(String name, PipelineResult a, PipelineResult b) {
    final label = 'pipeline $name';
    check('pipeline', label, a.gate.snake == b.gate.snake, 'snake');
    check('pipeline', label, a.gate.boxConf == b.gate.boxConf, 'boxConf');
    check('pipeline', label, a.gate.maskArea == b.gate.maskArea, 'maskArea ${a.gate.maskArea} != ${b.gate.maskArea}');
    check('pipeline', label, a.gate.snakeProbability == b.gate.snakeProbability, 'P(snake)');
    check('pipeline', label, a.exposureFixed == b.exposureFixed, 'exposureFixed');
    check('pipeline', label, a.cropWindow == b.cropWindow, 'cropWindow ${a.cropWindow} != ${b.cropWindow}');
    check('pipeline', label, a.classifierInputMean == b.classifierInputMean && a.classifierInputStd == b.classifierInputStd, 'classifier input mean/std');
    check('pipeline', label, a.answer.label == b.answer.label && a.answer.message == b.answer.message, 'verdict ${a.answer.label} != ${b.answer.label}');
    check('pipeline', label, a.answer.top3.length == b.answer.top3.length, 'top3 length');
    for (var i = 0; i < a.answer.top3.length && i < b.answer.top3.length; i++) {
      check('pipeline', label, a.answer.top3[i].classId == b.answer.top3[i].classId && a.answer.top3[i].probability == b.answer.top3[i].probability, 'top3[$i]');
    }
    final ao = a.classifierOutputs, bo = b.classifierOutputs;
    check('pipeline', label, (ao == null) == (bo == null), 'outputs null-ness');
    if (ao != null && bo != null) {
      check('pipeline', label, _listEq2(ao.embedding, bo.embedding) && _listEq2(ao.speciesLogits, bo.speciesLogits), 'classifier outputs');
    }
    check('pipeline', label, a.others.length == b.others.length, 'others length');
  }

  bool _listEq2(List<double> a, List<double> b) {
    if (a.length != b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (a[i] != b[i]) return false;
    }
    return true;
  }

  void report(int photos) {
    final lines = <String>[
      'NATIVE EXACTNESS: $comparisons comparisons over ${counts.length} functions, ${mismatches.length} mismatches, $photos real photos',
      for (final e in counts.entries) '  ${e.key}: ${e.value} comparisons',
      for (final m in mismatches.take(30)) 'MISMATCH $m',
    ];
    for (final l in lines) {
      // ignore: avoid_print
      print(l);
    }
  }
}
