import 'dart:ffi';
import 'dart:io' show Platform;
import 'dart:typed_data';

/// dart:ffi bindings to `libsg_pixels.so` (android/app/src/main/cpp/sg_pixels.c):
/// the photo path's pixel work in C, byte-identical to the Dart functions in
/// image_ops.dart and pipeline.dart, which stay as the fallback and as the
/// oracle (integration_test/native_exact_test.dart compares the two).
///
/// Only Android builds the library. Anywhere else, or if it cannot be opened,
/// [NativePixels.get] gives null and the callers use the Dart code.
///
/// Native memory comes from the library's own malloc (`sg_alloc`), so no
/// extra package is needed; the Dart side copies bytes in and out (a few ms
/// for a 10 MB photo, against hundreds of ms of pixel work).

/// The colour tables the Dart code builds (image_ops.dart), handed to C once so
/// the C code uses exactly the Dart values.
class LabTables {
  const LabTables({
    required this.gamma,
    required this.cbrt,
    required this.labToY,
    required this.labToIfy,
    required this.invGamma,
    required this.labCoeffs,
    required this.rgbCoeffs,
  });
  final Int32List gamma, cbrt, labToY, labToIfy, invGamma, labCoeffs, rgbCoeffs;
}

/// An RGB photo copied into native memory, to be used by several calls. Free it.
class NativeRgb {
  NativeRgb._(this._owner, this.ptr, this.width, this.height);
  final NativePixels _owner;
  final Pointer<Uint8> ptr;
  final int width, height;
  var _freed = false;

  void free() {
    if (_freed) return;
    _freed = true;
    _owner._free(ptr.cast());
  }
}

/// What [NativePixels.cropInputs] returns (the same as pipeline.dart's CropInputs plus the main input's stats).
class NativeCropOut {
  const NativeCropOut(this.main, this.mirrored, this.check, this.mean, this.std);
  final Float32List main;
  final Float32List? mirrored, check;
  final double? mean, std;
}

/// The mask step of afterGate: the number of mask pixels and, when the mask was
/// cleaned, the crop window (null when cleanMask or cropWindow gave null).
class NativeMaskWindow {
  const NativeMaskWindow(this.ones, this.window);
  final int ones;
  final (int, int, int, int)? window;
}

typedef _V = Void;
typedef _I = Int32;

class NativePixels {
  NativePixels._(this._lib)
      : _alloc = _lib.lookupFunction<Pointer<_V> Function(IntPtr), Pointer<_V> Function(int)>('sg_alloc'),
        _free = _lib.lookupFunction<Void Function(Pointer<_V>), void Function(Pointer<_V>)>('sg_free'),
        _setEnabled = _lib.lookupFunction<Void Function(_I), void Function(int)>('sg_set_enabled'),
        _getEnabled = _lib.lookupFunction<_I Function(), int Function()>('sg_get_enabled'),
        _setThreads = _lib.lookupFunction<Void Function(_I), void Function(int)>('sg_set_threads'),
        _getThreads = _lib.lookupFunction<_I Function(), int Function()>('sg_get_threads'),
        _version = _lib.lookupFunction<_I Function(), int Function()>('sg_version');

  final DynamicLibrary _lib;
  final Pointer<_V> Function(int) _alloc;
  final void Function(Pointer<_V>) _free;
  final void Function(int) _setEnabled, _setThreads;
  final int Function() _getEnabled, _getThreads, _version;

  static NativePixels? _instance;
  static var _tried = false;

  /// Why the library is not in use (null when it is, or was never tried).
  static String? unavailableReason;

  /// The library, opened and given the colour tables, or null when it is not
  /// available (not Android, not built, or it failed to load).
  static NativePixels? get(LabTables Function() tables) {
    if (_tried) return _instance;
    _tried = true;
    if (!Platform.isAndroid) {
      unavailableReason = 'not Android';
      return null;
    }
    try {
      final inst = NativePixels._(DynamicLibrary.open('libsg_pixels.so'));
      inst._init(tables());
      _instance = inst;
    } catch (e) {
      unavailableReason = '$e';
    }
    return _instance;
  }

  /// The library, if it is loaded and switched on; the switch is process-wide
  /// (one flag in the C library), so it reaches the pixel worker isolate too.
  static NativePixels? activeOrNull(LabTables Function() tables) {
    final n = get(tables);
    return n != null && n.enabled ? n : null;
  }

  /// Records a native failure that the caller then handled by running the Dart code.
  static String? lastFailure;
  static var failures = 0;

  int get version => _version();
  bool get enabled => _getEnabled() != 0;
  set enabled(bool on) => _setEnabled(on ? 1 : 0);

  /// Worker threads the C code may use (0 = automatic, up to 4).
  int get threads => _getThreads();
  set threads(int n) => _setThreads(n);

  void _init(LabTables t) {
    final m = _Mem(this);
    try {
      final rc = _lib.lookupFunction<
          _I Function(Pointer<Int32>, Pointer<Int32>, _I, Pointer<Int32>, Pointer<Int32>, Pointer<Int32>,
              Pointer<Int32>, Pointer<Int32>),
          int Function(Pointer<Int32>, Pointer<Int32>, int, Pointer<Int32>, Pointer<Int32>, Pointer<Int32>,
              Pointer<Int32>, Pointer<Int32>)>('sg_init')(
        m.int32s(t.gamma),
        m.int32s(t.cbrt),
        t.cbrt.length,
        m.int32s(t.labToY),
        m.int32s(t.labToIfy),
        m.int32s(t.invGamma),
        m.int32s(t.labCoeffs),
        m.int32s(t.rgbCoeffs),
      );
      if (rc != 0) throw StateError('sg_init failed ($rc)');
    } finally {
      m.free();
    }
  }

  void _check(int rc, String what) {
    if (rc < 0) throw StateError('native $what failed ($rc)');
  }

  // ------------------------------------------------------------ bindings

  late final _rgbToLab = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, Pointer<Uint8>, Pointer<Uint8>, Pointer<Uint8>),
      int Function(Pointer<Uint8>, int, int, Pointer<Uint8>, Pointer<Uint8>, Pointer<Uint8>)>('sg_rgb_to_lab');
  late final _labToRgb = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, Pointer<Uint8>, Pointer<Uint8>, _I, _I, Pointer<Uint8>),
      int Function(Pointer<Uint8>, Pointer<Uint8>, Pointer<Uint8>, int, int, Pointer<Uint8>)>('sg_lab_to_rgb');
  late final _clahe = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, Double, _I, _I, Pointer<Uint8>),
      int Function(Pointer<Uint8>, int, int, double, int, int, Pointer<Uint8>)>('sg_clahe');
  late final _fixExposure = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, Double, Double, Double, _I, _I, Pointer<Uint8>),
      int Function(Pointer<Uint8>, int, int, double, double, double, int, int, Pointer<Uint8>)>('sg_fix_exposure');
  late final _resize = {
    'area': _lib.lookupFunction<_I Function(Pointer<Uint8>, _I, _I, Pointer<Uint8>, _I, _I),
        int Function(Pointer<Uint8>, int, int, Pointer<Uint8>, int, int)>('sg_resize_area'),
    'linear': _lib.lookupFunction<_I Function(Pointer<Uint8>, _I, _I, Pointer<Uint8>, _I, _I),
        int Function(Pointer<Uint8>, int, int, Pointer<Uint8>, int, int)>('sg_resize_linear'),
  };
  late final _resizeFloat = _lib.lookupFunction<
      _I Function(Pointer<Float>, _I, _I, Pointer<Float>, _I, _I),
      int Function(Pointer<Float>, int, int, Pointer<Float>, int, int)>('sg_resize_linear_float');
  late final _letterbox = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, _I, Pointer<Int32>, Pointer<Uint8>),
      int Function(Pointer<Uint8>, int, int, int, Pointer<Int32>, Pointer<Uint8>)>('sg_letterbox');
  late final _normalise = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, Pointer<Double>, Pointer<Double>, Double, Pointer<Float>),
      int Function(Pointer<Uint8>, int, int, Pointer<Double>, Pointer<Double>, double, Pointer<Float>)>('sg_normalise');
  late final _letterboxNormalise = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, _I, Pointer<Int32>, Pointer<Double>, Pointer<Double>, Double, Pointer<Float>),
      int Function(Pointer<Uint8>, int, int, int, Pointer<Int32>, Pointer<Double>, Pointer<Double>, double,
          Pointer<Float>)>('sg_letterbox_normalise');
  late final _detectorInput = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, _I, _I, Pointer<Float>),
      int Function(Pointer<Uint8>, int, int, int, int, Pointer<Float>)>('sg_detector_input');
  late final _unletterboxMask = _lib.lookupFunction<
      _I Function(Pointer<Float>, _I, _I, _I, Double, Pointer<Uint8>, Pointer<Int64>),
      int Function(Pointer<Float>, int, int, int, double, Pointer<Uint8>, Pointer<Int64>)>('sg_unletterbox_mask');
  late final _unletterboxPlane = _lib.lookupFunction<
      _I Function(Pointer<Float>, _I, _I, _I, Pointer<Float>),
      int Function(Pointer<Float>, int, int, int, Pointer<Float>)>('sg_unletterbox_plane');
  late final _morph = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, _I, Pointer<Uint8>),
      int Function(Pointer<Uint8>, int, int, int, Pointer<Uint8>)>('sg_morph');
  late final _components = _lib.lookupFunction<
      Int64 Function(Pointer<Uint8>, _I, _I, _I, Pointer<Int32>, Pointer<Int32>, Int64),
      int Function(Pointer<Uint8>, int, int, int, Pointer<Int32>, Pointer<Int32>, int)>('sg_connected_components');
  late final _cleanMask = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, _I, Double, Double, Double, Pointer<Uint8>),
      int Function(Pointer<Uint8>, int, int, int, double, double, double, Pointer<Uint8>)>('sg_clean_mask');
  late final _cropWindow = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, Double, Pointer<Int32>),
      int Function(Pointer<Uint8>, int, int, double, Pointer<Int32>)>('sg_crop_window');
  late final _maskWindow = _lib.lookupFunction<
      _I Function(Pointer<Float>, _I, _I, _I, Double, _I, _I, Double, _I, Double, Double, Double, Double,
          Pointer<Int64>, Pointer<Int32>),
      int Function(Pointer<Float>, int, int, int, double, int, int, double, int, double, double, double, double,
          Pointer<Int64>, Pointer<Int32>)>('sg_mask_window');
  late final _crop = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, _I, _I, _I, _I, Pointer<Uint8>),
      int Function(Pointer<Uint8>, int, int, int, int, int, int, Pointer<Uint8>)>('sg_crop');
  late final _mirror = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, Pointer<Uint8>),
      int Function(Pointer<Uint8>, int, int, Pointer<Uint8>)>('sg_mirror');
  late final _meanStd = _lib.lookupFunction<
      _I Function(Pointer<Float>, Int64, Pointer<Double>),
      int Function(Pointer<Float>, int, Pointer<Double>)>('sg_mean_std');
  late final _cropInputs = _lib.lookupFunction<
      _I Function(Pointer<Uint8>, _I, _I, Pointer<Int32>, _I, Pointer<Int32>, Pointer<Double>, Pointer<Double>, Double,
          _I, _I, Pointer<Float>, Pointer<Float>, Pointer<Float>, Pointer<Double>),
      int Function(Pointer<Uint8>, int, int, Pointer<Int32>, int, Pointer<Int32>, Pointer<Double>, Pointer<Double>,
          double, int, int, Pointer<Float>, Pointer<Float>, Pointer<Float>, Pointer<Double>)>('sg_crop_inputs');

  // ------------------------------------------------------------ exposure

  /// fix_exposure on RGB bytes; null when the mean is inside [below, above] (the photo stays as it is).
  Uint8List? fixExposure(Uint8List rgb, int w, int h, double below, double above, double clip, int tx, int ty) {
    final m = _Mem(this);
    try {
      final out = m.bytes(rgb.length);
      final rc = _fixExposure(m.upload(rgb), w, h, below, above, clip, tx, ty, out);
      _check(rc, 'fixExposure');
      return rc == 0 ? null : Uint8List.fromList(out.asTypedList(rgb.length));
    } finally {
      m.free();
    }
  }

  (Uint8List, Uint8List, Uint8List) rgbToLab(Uint8List rgb, int w, int h) {
    final m = _Mem(this);
    try {
      final n = w * h;
      final l = m.bytes(n), a = m.bytes(n), b = m.bytes(n);
      _check(_rgbToLab(m.upload(rgb), w, h, l, a, b), 'rgbToLab');
      return (
        Uint8List.fromList(l.asTypedList(n)),
        Uint8List.fromList(a.asTypedList(n)),
        Uint8List.fromList(b.asTypedList(n))
      );
    } finally {
      m.free();
    }
  }

  Uint8List labToRgb(int w, int h, Uint8List l, Uint8List a, Uint8List b) {
    final m = _Mem(this);
    try {
      final out = m.bytes(w * h * 3);
      _check(_labToRgb(m.upload(l), m.upload(a), m.upload(b), w, h, out), 'labToRgb');
      return Uint8List.fromList(out.asTypedList(w * h * 3));
    } finally {
      m.free();
    }
  }

  Uint8List clahe(Uint8List src, int w, int h, double clip, int tx, int ty) {
    final m = _Mem(this);
    try {
      final out = m.bytes(w * h);
      _check(_clahe(m.upload(src), w, h, clip, tx, ty, out), 'clahe');
      return Uint8List.fromList(out.asTypedList(w * h));
    } finally {
      m.free();
    }
  }

  // ------------------------------------------------------------ resize and model inputs

  Uint8List resizeArea(Uint8List rgb, int sw, int sh, int w, int h) => _resizeWith('area', rgb, sw, sh, w, h);
  Uint8List resizeLinear(Uint8List rgb, int sw, int sh, int w, int h) => _resizeWith('linear', rgb, sw, sh, w, h);

  Uint8List _resizeWith(String kind, Uint8List rgb, int sw, int sh, int w, int h) {
    final m = _Mem(this);
    try {
      final out = m.bytes(w * h * 3);
      _check(_resize[kind]!(m.upload(rgb), sw, sh, out, w, h), 'resize $kind');
      return Uint8List.fromList(out.asTypedList(w * h * 3));
    } finally {
      m.free();
    }
  }

  Float32List resizeLinearFloat(Float32List src, int sw, int sh, int w, int h) {
    final m = _Mem(this);
    try {
      final out = m.floats(w * h);
      _check(_resizeFloat(m.uploadFloats(src), sw, sh, out, w, h), 'resizeLinearFloat');
      return Float32List.fromList(out.asTypedList(w * h));
    } finally {
      m.free();
    }
  }

  Uint8List letterbox(Uint8List rgb, int w, int h, int size, List<int> pad) {
    final m = _Mem(this);
    try {
      final out = m.bytes(size * size * 3);
      _check(_letterbox(m.upload(rgb), w, h, size, m.int32s(Int32List.fromList(pad)), out), 'letterbox');
      return Uint8List.fromList(out.asTypedList(size * size * 3));
    } finally {
      m.free();
    }
  }

  Float32List normalise(Uint8List canvas, int w, int h, List<double> mean, List<double> std, double scale) {
    final m = _Mem(this);
    try {
      final out = m.floats(3 * w * h);
      _check(_normalise(m.upload(canvas), w, h, m.doubles(mean), m.doubles(std), scale, out), 'normalise');
      return Float32List.fromList(out.asTypedList(3 * w * h));
    } finally {
      m.free();
    }
  }

  /// letterbox then normalise, in one call (the model input for a photo or crop).
  Float32List letterboxInput(
      Uint8List rgb, int w, int h, int size, List<int> pad, List<double> mean, List<double> std, double scale) {
    final m = _Mem(this);
    try {
      final out = m.floats(3 * size * size);
      _check(
          _letterboxNormalise(
              m.upload(rgb), w, h, size, m.int32s(Int32List.fromList(pad)), m.doubles(mean), m.doubles(std), scale, out),
          'letterboxInput');
      return Float32List.fromList(out.asTypedList(3 * size * size));
    } finally {
      m.free();
    }
  }

  Float32List detectorInput(Uint8List rgb, int w, int h, int size, int padValue) {
    final m = _Mem(this);
    try {
      final out = m.floats(3 * size * size);
      _check(_detectorInput(m.upload(rgb), w, h, size, padValue, out), 'detectorInput');
      return Float32List.fromList(out.asTypedList(3 * size * size));
    } finally {
      m.free();
    }
  }

  // ------------------------------------------------------------ mask

  /// The U-Net probability (size x size) as a photo-sized 0/1 mask, and its number of ones.
  (Uint8List, int) unletterboxMask(Float32List probability, int height, int width, int size, double threshold) {
    final m = _Mem(this);
    try {
      final mask = m.bytes(width * height);
      final ones = m.int64s(1);
      _check(_unletterboxMask(m.uploadFloats(probability), size, height, width, threshold, mask, ones), 'unletterboxMask');
      return (Uint8List.fromList(mask.asTypedList(width * height)), ones.value);
    } finally {
      m.free();
    }
  }

  /// The resized float plane before the threshold (for the exactness test).
  Float32List unletterboxPlane(Float32List probability, int height, int width, int size) {
    final m = _Mem(this);
    try {
      final out = m.floats(width * height);
      _check(_unletterboxPlane(m.uploadFloats(probability), size, height, width, out), 'unletterboxPlane');
      return Float32List.fromList(out.asTypedList(width * height));
    } finally {
      m.free();
    }
  }

  Uint8List morph(Uint8List mask, int w, int h, {required bool dilate}) {
    final m = _Mem(this);
    try {
      final out = m.bytes(w * h);
      _check(_morph(m.upload(mask), w, h, dilate ? 1 : 0, out), 'morph');
      return Uint8List.fromList(out.asTypedList(w * h));
    } finally {
      m.free();
    }
  }

  (Int32List, List<int>) connectedComponents(Uint8List mask, int w, int h, {int connectivity = 8}) {
    final m = _Mem(this);
    try {
      final n = w * h;
      final labels = m.bytes(n * 4).cast<Int32>();
      final areas = m.bytes((n + 2) * 4).cast<Int32>();
      final count = _components(m.upload(mask), w, h, connectivity, labels, areas, n + 2);
      _check(count, 'connectedComponents');
      return (Int32List.fromList(labels.asTypedList(n)), areas.asTypedList(count).toList());
    } finally {
      m.free();
    }
  }

  Uint8List? cleanMask(Uint8List mask, int w, int h,
      {required int connectivity,
      required double minLargestShare,
      required double keepShareOfLargest,
      required double keepShareOfPhoto}) {
    final m = _Mem(this);
    try {
      final out = m.bytes(w * h);
      final rc = _cleanMask(m.upload(mask), w, h, connectivity, minLargestShare, keepShareOfLargest, keepShareOfPhoto, out);
      _check(rc, 'cleanMask');
      return rc == 0 ? null : Uint8List.fromList(out.asTypedList(w * h));
    } finally {
      m.free();
    }
  }

  (int, int, int, int)? cropWindow(Uint8List mask, int height, int width, double padding) {
    final m = _Mem(this);
    try {
      final w = m.int32s(Int32List(4));
      final rc = _cropWindow(m.upload(mask), height, width, padding, w);
      _check(rc, 'cropWindow');
      if (rc == 0) return null;
      final v = w.asTypedList(4);
      return (v[0], v[1], v[2], v[3]);
    } finally {
      m.free();
    }
  }

  /// unletterboxMask, cleanMask and cropWindow in one call, with the mask kept in native memory.
  /// The mask is cleaned when [always] or when [confOk] and its share of the photo is above 0 and at least [gateMaskArea].
  NativeMaskWindow maskWindow(Float32List probability, int height, int width, int size,
      {required double threshold,
      required bool always,
      required bool confOk,
      required double gateMaskArea,
      required int connectivity,
      required double minLargestShare,
      required double keepShareOfLargest,
      required double keepShareOfPhoto,
      required double padding}) {
    final m = _Mem(this);
    try {
      final ones = m.int64s(1);
      final win = m.int32s(Int32List(4));
      final rc = _maskWindow(m.uploadFloats(probability), size, height, width, threshold, always ? 1 : 0, confOk ? 1 : 0,
          gateMaskArea, connectivity, minLargestShare, keepShareOfLargest, keepShareOfPhoto, padding, ones, win);
      _check(rc, 'maskWindow');
      final v = win.asTypedList(4);
      return NativeMaskWindow(ones.value, rc == 1 ? (v[0], v[1], v[2], v[3]) : null);
    } finally {
      m.free();
    }
  }

  // ------------------------------------------------------------ crop

  /// A photo kept in native memory for several [cropInputs] calls.
  NativeRgb upload(Uint8List rgb, int width, int height) {
    final p = _alloc(rgb.length).cast<Uint8>();
    p.asTypedList(rgb.length).setAll(0, rgb);
    return NativeRgb._(this, p, width, height);
  }

  Uint8List crop(Uint8List rgb, int w, int h, int top, int bottom, int left, int right) {
    final m = _Mem(this);
    try {
      final n = (right - left) * (bottom - top) * 3;
      final out = m.bytes(n);
      _check(_crop(m.upload(rgb), w, h, top, bottom, left, right, out), 'crop');
      return Uint8List.fromList(out.asTypedList(n));
    } finally {
      m.free();
    }
  }

  Uint8List mirror(Uint8List rgb, int w, int h) {
    final m = _Mem(this);
    try {
      final out = m.bytes(w * h * 3);
      _check(_mirror(m.upload(rgb), w, h, out), 'mirror');
      return Uint8List.fromList(out.asTypedList(w * h * 3));
    } finally {
      m.free();
    }
  }

  /// Mean and standard deviation of a model input (the loop in pipeline.dart's _crops).
  (double, double) meanStd(Float32List v) {
    final m = _Mem(this);
    try {
      final out = m.doubles(const [0, 0]);
      _check(_meanStd(m.uploadFloats(v), v.length, out), 'meanStd');
      final r = out.asTypedList(2);
      return (r[0], r[1]);
    } finally {
      m.free();
    }
  }

  /// One crop's model inputs (pipeline.dart's cropInputs): the classifier's, its mirror
  /// image's with [mirror], and the snake check's when [checkSize] > 0. [window] is
  /// (top, bottom, left, right) or null for the whole photo.
  NativeCropOut cropInputs(NativeRgb rgb, (int, int, int, int)? window, int size, List<int> pad, List<double> mean,
      List<double> std, double scale,
      {required bool mirror, required int checkSize, bool withStats = false}) {
    final m = _Mem(this);
    try {
      final win = window == null ? nullptr.cast<Int32>() : m.int32s(Int32List.fromList([window.$1, window.$2, window.$3, window.$4]));
      final main = m.floats(3 * size * size);
      final mir = mirror ? m.floats(3 * size * size) : nullptr.cast<Float>();
      final chk = checkSize > 0 ? m.floats(3 * checkSize * checkSize) : nullptr.cast<Float>();
      final stats = withStats ? m.doubles(const [0, 0]) : nullptr.cast<Double>();
      final rc = _cropInputs(rgb.ptr, rgb.width, rgb.height, win, size, m.int32s(Int32List.fromList(pad)), m.doubles(mean),
          m.doubles(std), scale, mirror ? 1 : 0, checkSize, main, mir, chk, stats);
      _check(rc, 'cropInputs');
      return NativeCropOut(
        Float32List.fromList(main.asTypedList(3 * size * size)),
        mirror ? Float32List.fromList(mir.asTypedList(3 * size * size)) : null,
        checkSize > 0 ? Float32List.fromList(chk.asTypedList(3 * checkSize * checkSize)) : null,
        withStats ? stats.asTypedList(2)[0] : null,
        withStats ? stats.asTypedList(2)[1] : null,
      );
    } finally {
      m.free();
    }
  }
}

/// Native allocations of one call, freed together.
class _Mem {
  _Mem(this._n);
  final NativePixels _n;
  final _ptrs = <Pointer<_V>>[];

  Pointer<Uint8> bytes(int n) {
    final p = _n._alloc(n);
    if (p == nullptr) throw StateError('native allocation of $n bytes failed');
    _ptrs.add(p);
    return p.cast();
  }

  Pointer<Float> floats(int n) => bytes(n * 4).cast();

  Pointer<Uint8> upload(Uint8List d) {
    final p = bytes(d.length);
    p.asTypedList(d.length).setAll(0, d);
    return p;
  }

  Pointer<Float> uploadFloats(Float32List d) {
    final p = floats(d.length);
    p.asTypedList(d.length).setAll(0, d);
    return p;
  }

  Pointer<Int32> int32s(Int32List d) {
    final p = bytes(d.length * 4).cast<Int32>();
    p.asTypedList(d.length).setAll(0, d);
    return p;
  }

  Pointer<Int64> int64s(int n) => bytes(n * 8).cast();

  Pointer<Double> doubles(List<double> d) {
    final p = bytes(d.length * 8).cast<Double>();
    final view = p.asTypedList(d.length);
    for (var i = 0; i < d.length; i++) {
      view[i] = d[i];
    }
    return p;
  }

  void free() {
    for (final p in _ptrs) {
      _n._free(p);
    }
    _ptrs.clear();
  }
}
