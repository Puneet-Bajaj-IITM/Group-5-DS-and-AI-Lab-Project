import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../services/voting_queue.dart';
import '../services/classifier.dart';
import '../widgets/common.dart';
import '../ui/brand.dart';
import '../inference/detections.dart' show Track;
import '../inference/live_session.dart';
import '../inference/pipeline.dart';
import '../models/last_capture.dart';
import '../models/verdict.dart';
import '../state/app_state.dart';

class LiveEvidence {
  LiveEvidence(this.jpegs, this.offsets, this.started);
  final List<Uint8List> jpegs;
  final List<int> offsets;
  final DateTime started;
}

/// Live preview with the model checking frames continuously (box drawn over
/// the preview, answer steadied by the video lock) and explicit still capture
/// for community review.
class LiveReviewScreen extends StatefulWidget {
  const LiveReviewScreen({super.key});
  @override
  State<LiveReviewScreen> createState() => _LiveReviewScreenState();
}

class _LiveReviewScreenState extends State<LiveReviewScreen>
    with WidgetsBindingObserver {
  CameraController? _camera;
  final _frames = <Uint8List>[];
  final _offsets = <int>[];
  final _started = DateTime.now();
  final _clock = Stopwatch()..start();
  bool _busy = false;
  bool _opening = false;
  int _generation = 0;
  String? _error;
  Identification? _identification;
  PipelineResult? _lastFrame;
  bool _analyzing = false;
  LiveSnakeClassifier? _classifier;

  /// The two-lane live session (boxes on every frame the detector can take,
  /// verdict on the newest frame); null falls back to identifyFrame.
  LiveSession? _live;
  StreamSubscription<LiveView>? _liveViews;
  LiveView? _view;
  bool _diagnostics = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    unawaited(_open());
  }

  Future<void> _open() async {
    if (_opening || !mounted) return;
    _opening = true;
    final generation = ++_generation;
    final classifier = context.read<AppState>().classifier;
    _classifier = classifier is LiveSnakeClassifier && !classifier.isDemo
        ? classifier
        : null;
    CameraController? camera;
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) throw StateError('No camera available');
      final rear = cameras.where(
        (c) => c.lensDirection == CameraLensDirection.back,
      );
      camera = CameraController(
        rear.isEmpty ? cameras.first : rear.first,
        ResolutionPreset.high,
        enableAudio: false,
      );
      await camera.initialize();
      if (!mounted || generation != _generation) {
        await camera.dispose();
        return;
      }
      setState(() {
        _camera = camera;
        _error = null;
      });
      if (_classifier != null) {
        await _classifier!.resetLiveSession();
        final c = _classifier;
        if (_live == null && c is OnnxSnakeClassifier) {
          // Opening copies and checks four models, which can take seconds; if
          // the screen closed meanwhile, close the session it no longer owns.
          final opened = await LiveSession.open(c);
          // Closed or sent to the background meanwhile: let go of the models
          // (a resume opens them again, quickly: the files are checked once).
          if (!mounted || generation != _generation) {
            await opened?.close();
            return;
          }
          _live = opened;
          _liveViews = opened?.views.listen(
            (v) {
              // The view says whether a lane is failing; a good view clears it.
              if (mounted) {
                setState(() {
                  _view = v;
                  _error = v.error == null ? null : 'Live analysis unavailable. Keep away and use community review.';
                });
              }
            },
            onError: (Object _) {
              if (mounted) {
                setState(() => _error = 'Live analysis unavailable. Keep away and use community review.');
              }
            },
          );
        }
        _live?.reset();
        _view = null;
        if (!mounted || generation != _generation) return;
        await camera.startImageStream(
          (image) => _live != null
              ? _offer(image, camera!, generation)
              : _analyze(image, camera!, generation),
        );
      }
    } catch (_) {
      await camera?.dispose();
      // Never leave the disposed controller on screen or behind Capture.
      if (mounted && identical(_camera, camera)) setState(() => _camera = null);
      if (mounted && generation == _generation) {
        setState(
          () => _error = 'Camera unavailable. Check permission or use a photo.',
        );
      }
    } finally {
      _opening = false;
      if (mounted &&
          generation != _generation &&
          _camera == null &&
          WidgetsBinding.instance.lifecycleState == AppLifecycleState.resumed) {
        unawaited(_open());
      }
    }
  }

  void _offer(CameraImage image, CameraController camera, int generation) {
    final live = _live;
    if (live == null || _busy || !mounted || generation != _generation) return;
    live.offer(_frameOf(image, camera, copy: false));
  }

  LiveCameraFrame _frameOf(CameraImage image, CameraController camera, {required bool copy}) => LiveCameraFrame(
        width: image.width,
        height: image.height,
        format: image.format.group.name,
        offsetMs: _clock.elapsedMilliseconds,
        sensorOrientation: camera.description.sensorOrientation,
        deviceOrientation: camera.value.deviceOrientation.name,
        frontFacing: camera.description.lensDirection == CameraLensDirection.front,
        planes: image.planes
            .map((p) => LiveCameraPlane(copy ? Uint8List.fromList(p.bytes) : p.bytes, p.bytesPerRow, p.bytesPerPixel))
            .toList(),
      );

  Future<void> _analyze(
    CameraImage image,
    CameraController camera,
    int generation,
  ) async {
    final classifier = _classifier;
    if (classifier == null ||
        _analyzing ||
        _busy ||
        !mounted ||
        generation != _generation) {
      return;
    }
    _analyzing = true;
    try {
      final result = await classifier.identifyFrame(_frameOf(image, camera, copy: true));
      if (mounted && generation == _generation) {
        setState(() {
          _identification = result;
          final c = _classifier;
          _lastFrame = c is OnnxSnakeClassifier ? c.lastFrame : null;
          _error = null;
        });
      }
    } catch (_) {
      if (mounted && generation == _generation) {
        setState(() {
          _identification = null;
          _error =
              'Live analysis unavailable. Keep away and use community review.';
        });
      }
    } finally {
      _analyzing = false;
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      _generation++;
      _identification = null;
      _live?.reset();
      _view = null;
      final camera = _camera;
      _camera = null;
      unawaited(camera?.dispose());
      if (mounted) setState(() {});
    } else if (state == AppLifecycleState.resumed) {
      unawaited(_open());
    }
  }

  Future<void> _capture() async {
    final camera = _camera;
    if (_busy ||
        camera == null ||
        !camera.value.isInitialized ||
        _frames.length >= 3) {
      return;
    }
    setState(() => _busy = true);
    try {
      final offset = _clock.elapsedMilliseconds;
      final picture = await camera.takePicture();
      final jpeg = await compute(votingJpeg, await picture.readAsBytes());
      if (mounted) {
        setState(() {
          _frames.add(jpeg);
          _offsets.add(offset);
          _error = null;
        });
        // Capturing a view while the live answer shows a snake makes it the snake the chat talks about.
        final shown = _identification;
        if (shown != null && shown.snakeFound) {
          unawaited(context.read<AppState>().rememberCapture(shown, source: CaptureSource.live));
        }
      }
    } catch (_) {
      if (mounted) {
        setState(
          () => _error =
              'Could not capture this view. Your earlier stills are kept.',
        );
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final lang = snakeLanguageOf(context);
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        fit: StackFit.expand,
        children: [
          Positioned.fill(
            child: _camera?.value.isInitialized == true
                ? _buildFullScreenPreview(_camera!, lang)
                : Center(
                    child: Text(
                      _error ?? 'Opening camera…',
                      style: const TextStyle(color: Colors.white),
                      textAlign: TextAlign.center,
                    ),
                  ),
          ),
          Positioned.fill(
            child: SafeArea(
              child: Column(
                children: [
                  Padding(
                    padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
                    child: Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Material(
                          color: Colors.black54,
                          shape: const CircleBorder(),
                          child: IconButton(
                            onPressed: () => Navigator.of(context).pop(),
                            icon: const Icon(Icons.arrow_back, color: Colors.white),
                            tooltip: 'Back',
                          ),
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: _live != null
                              ? GestureDetector(
                                  onLongPress: () => setState(() => _diagnostics = !_diagnostics),
                                  child: _LiveStatus(text: _liveText(_view, lang), verdict: _liveVerdict(_view)),
                                )
                              : _LiveStatus(
                                  text: _classifier == null
                                      ? 'Live model not connected in this build. Preview and evidence capture are available.'
                                      : _identification == null
                                      ? (_lastFrame?.gate.snake == true ? snakeInViewIdentifying : 'Looking for a snake…')
                                      : !_identification!.snakeFound
                                      ? 'No snake detected. This does not mean the area is safe.'
                                      : '${_identification!.verdict.title} · ${_identification!.topSpecies?.nameForLanguage(lang) ?? _identification!.reason}',
                                  verdict: _identification?.snakeFound == true ? _identification!.verdict : null,
                                ),
                        ),
                        const SizedBox(width: 8),
                        Material(
                          color: Colors.black54,
                          shape: const CircleBorder(),
                          child: IconButton(
                            onPressed: () => showSnakeLanguagePicker(context),
                            icon: const Icon(Icons.translate_rounded, color: Colors.white),
                            tooltip: 'Snake name language',
                          ),
                        ),
                      ],
                    ),
                  ),
                Padding(
                  padding: const EdgeInsets.fromLTRB(16, 6, 16, 0),
                  child: Container(
                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                    decoration: BoxDecoration(
                      color: Colors.black45,
                      borderRadius: BorderRadius.circular(999),
                    ),
                    child: const Text(
                      'Stay away. Capture 1–3 clear views of the same snake.',
                      style: TextStyle(color: Colors.white, fontSize: 12),
                      textAlign: TextAlign.center,
                    ),
                  ),
                ),
                if (_live != null && _diagnostics && _view != null)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(12, 6, 12, 0),
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                      decoration: BoxDecoration(
                        color: Colors.black54,
                        borderRadius: BorderRadius.circular(8),
                      ),
                      child: Text(
                        'Boxes ${_view!.boxFps.toStringAsFixed(1)}/s (${_view!.boxMs.round()} ms) · '
                        'verdict ${_view!.verdictFps.toStringAsFixed(1)}/s (${_view!.verdictMs.round()} ms) · '
                        'threads ${_view!.threads.$1}+${_view!.threads.$2} · skipped ${_view!.skippedByGate}',
                        style: const TextStyle(
                          color: Colors.white,
                          fontSize: 12,
                          fontFeatures: [FontFeature.tabularFigures()],
                        ),
                      ),
                    ),
                  ),
                const Spacer(),
                if (_error != null && _camera?.value.isInitialized == true)
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                      decoration: BoxDecoration(
                        color: Colors.black54,
                        borderRadius: BorderRadius.circular(8),
                      ),
                      child: Text(_error!, style: const TextStyle(color: Colors.white)),
                    ),
                  ),
                if (_frames.isNotEmpty)
                  SizedBox(
                    height: 84,
                    child: ListView(
                      scrollDirection: Axis.horizontal,
                      padding: const EdgeInsets.symmetric(horizontal: 12),
                      children: [
                        for (var i = 0; i < _frames.length; i++)
                          Stack(
                            children: [
                              Padding(
                                padding: const EdgeInsets.all(4),
                                child: ClipRRect(
                                  borderRadius: BorderRadius.circular(8),
                                  child: Image.memory(
                                    _frames[i],
                                    width: 90,
                                    fit: BoxFit.cover,
                                  ),
                                ),
                              ),
                              IconButton(
                                onPressed: _busy
                                    ? null
                                    : () => setState(() {
                                        _frames.removeAt(i);
                                        _offsets.removeAt(i);
                                      }),
                                tooltip: 'Remove view ${i + 1}',
                                icon: const Icon(Icons.close, color: Colors.white),
                                style: IconButton.styleFrom(backgroundColor: Colors.black54),
                              ),
                            ],
                          ),
                      ],
                    ),
                  ),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.fromLTRB(12, 10, 12, 14),
                  decoration: const BoxDecoration(
                    gradient: LinearGradient(
                      begin: Alignment.topCenter,
                      end: Alignment.bottomCenter,
                      colors: [Colors.transparent, Colors.black87],
                    ),
                  ),
                  child: Wrap(
                    alignment: WrapAlignment.center,
                    spacing: 10,
                    runSpacing: 8,
                    children: [
                      OutlinedButton(
                        style: OutlinedButton.styleFrom(
                          foregroundColor: Colors.white,
                          side: const BorderSide(color: Colors.white70),
                          backgroundColor: Colors.black38,
                        ),
                        onPressed: _busy || _frames.length >= 3 || _camera == null
                            ? null
                            : _capture,
                        child: Text(
                          _busy
                              ? 'Saving still…'
                              : 'Capture view (${_frames.length}/3)',
                        ),
                      ),
                      FilledButton(
                        onPressed: _busy || _frames.isEmpty
                            ? null
                            : () => Navigator.pop(
                                context,
                                LiveEvidence(
                                  List.of(_frames),
                                  List.of(_offsets),
                                  _started,
                                ),
                              ),
                        child: const Text('Review and share'),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
        ],
      ),
    );
  }

  /// Sizes the camera preview to its oriented aspect ratio (e.g. 9:16 in
  /// portrait, rather than the sensor's landscape ratio) and covers the full
  /// screen so the preview and its overlaid snake boxes stay aligned.
  Widget _buildFullScreenPreview(CameraController camera, String lang) {
    final orientation = camera.value.lockedCaptureOrientation ?? camera.value.deviceOrientation;
    final isLandscape = orientation == DeviceOrientation.landscapeLeft ||
        orientation == DeviceOrientation.landscapeRight;
    final previewRatio = isLandscape ? camera.value.aspectRatio : 1 / camera.value.aspectRatio;
    final overlay = _live != null
        ? _liveBoxes(_view, lang)
        : _lastFrame?.gate.snake == true &&
            _lastFrame!.gate.box != null &&
            _identification?.snakeFound == true
        ? SnakeBoxOverlay(
            box: _lastFrame!.gate.box!,
            imageSize: Size(_lastFrame!.width.toDouble(), _lastFrame!.height.toDouble()),
            fit: BoxFit.cover,
            color: VerdictStyle.of(_identification!.verdict).background,
            label: _identification!.topSpecies?.nameForLanguage(lang) ?? _identification!.verdict.title,
          )
        : null;

    return LayoutBuilder(
      builder: (context, constraints) {
        final size = constraints.biggest;
        if (size.isEmpty) return const SizedBox.shrink();
        final screenRatio = size.width / size.height;
        final double w, h;
        if (previewRatio > screenRatio) {
          h = size.height;
          w = h * previewRatio;
        } else {
          w = size.width;
          h = w / previewRatio;
        }
        return Stack(
          fit: StackFit.expand,
          children: [
            ClipRect(
              child: OverflowBox(
                minWidth: w,
                maxWidth: w,
                minHeight: h,
                maxHeight: h,
                alignment: Alignment.center,
                child: CameraPreview(camera),
              ),
            ),
            ?overlay,
          ],
        );
      },
    );
  }

  /// The same wording identifyFrame's answers get below.
  String _liveText(LiveView? v, String lang) {
    final id = v?.identification;
    if (v == null || !v.answered || id == null) {
      return v?.snakeInView == true ? snakeInViewIdentifying : 'Looking for a snake…';
    }
    if (!id.snakeFound) return 'No snake detected. This does not mean the area is safe.';
    return '${id.verdict.title} · ${id.topSpecies?.nameForLanguage(lang) ?? id.reason}';
  }

  Verdict? _liveVerdict(LiveView? v) =>
      v?.identification?.snakeFound == true ? v!.identification!.verdict : null;

  /// Only snakes the verdict lane has confirmed get a box, in the verdict's
  /// colour with its name. The detector alone also fires on stripes, ropes and
  /// other long objects, so a box it has not confirmed is never drawn: an
  /// unconfirmed box would read as a result. Tracking still runs on every
  /// frame; this only decides what is drawn.
  Widget? _liveBoxes(LiveView? v, String lang) {
    if (v == null || v.tracks.isEmpty || v.width == 0) return null;
    final verdict = _liveVerdict(v);
    final boxes = <OverlayBox>[];
    for (final t in v.tracks) {
      final named = v.names[t.id];
      if (named != null) {
        // Several snakes: each one is confirmed and named on its own.
        if (named.snakeFound) boxes.add(_confirmedBox(t, named, lang));
      } else if (v.names.isEmpty && t.id == v.mainTrack && verdict != null) {
        // The snake the verdict is about.
        boxes.add(_confirmedBox(t, v.identification!, lang));
      }
    }
    if (boxes.isEmpty) return null;
    return SnakeBoxesOverlay(
      imageSize: Size(v.width.toDouble(), v.height.toDouble()),
      fit: BoxFit.cover,
      boxes: boxes,
    );
  }

  OverlayBox _confirmedBox(Track t, Identification id, String lang) => OverlayBox(
        t.box,
        VerdictStyle.of(id.verdict).background,
        label: id.topSpecies?.nameForLanguage(lang) ?? id.verdict.title,
        main: true,
      );
}

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _generation++;
    unawaited(_liveViews?.cancel());
    unawaited(_live?.close());
    _clock.stop();
    unawaited(_camera?.dispose());
    super.dispose();
  }
}


class _LiveStatus extends StatelessWidget {
  const _LiveStatus({required this.text, this.verdict});
  final String text;
  final Verdict? verdict;

  @override
  Widget build(BuildContext context) {
    final style = verdict == null ? null : VerdictStyle.of(verdict!);
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: style?.background ?? Brand.forest800,
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(children: [
        Icon(style?.icon ?? Icons.radar_rounded, color: style?.foreground ?? Colors.white),
        const SizedBox(width: 10),
        Expanded(
          child: Text(text,
              style: TextStyle(color: style?.foreground ?? Colors.white, fontWeight: FontWeight.w700, fontSize: 15)),
        ),
      ]),
    );
  }
}
