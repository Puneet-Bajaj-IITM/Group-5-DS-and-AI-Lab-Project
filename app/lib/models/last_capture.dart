import 'verdict.dart';

/// Where a capture came from.
enum CaptureSource { photo, video, live }

/// The snake the user captured most recently. The chat talks about it by default.
class LastCapture {
  const LastCapture({
    required this.time,
    required this.source,
    required this.verdict,
    required this.isDemo,
    this.speciesId,
    this.name,
    this.scientificName,
    this.confidence,
    this.photoPath,
  });

  /// The answer the app showed, for the worst snake when there are several. A "no snake" result is not a capture.
  static LastCapture? from(Identification identification, {required CaptureSource source, String? photoPath, DateTime? time}) {
    if (!identification.snakeFound) return null;
    final worst = identification.mostSevere;
    if (!worst.snakeFound) return null;
    final top = worst.top.isEmpty ? null : worst.top.first;
    final probability = top?.probability;
    return LastCapture(
      time: time ?? DateTime.now(),
      source: source,
      verdict: worst.verdict,
      isDemo: worst.isDemo,
      speciesId: top?.species.id,
      name: top?.species.displayName,
      scientificName: top?.species.name,
      // Saved results from before the app kept percentages carry NaN.
      confidence: probability == null || probability.isNaN ? null : probability.clamp(0.0, 1.0).toDouble(),
      photoPath: photoPath,
    );
  }

  final DateTime time;
  final CaptureSource source;
  final Verdict verdict;
  final bool isDemo;
  final int? speciesId;
  final String? name, scientificName;
  final double? confidence;
  final String? photoPath;

  /// Name for display: the common name, or a plain description when the species is not known.
  String get title => name ?? 'Unidentified snake';

  /// "Spectacled (Indian) cobra · Dangerous" and so on.
  String summary({String? age}) => [
    title,
    verdict.title,
    if (isDemo) 'Demo',
    ?age,
  ].join(' · ');

  /// The fields the chat pipeline reads (rag/chat.py `_apply_context`), plus the verdict.
  Map<String, dynamic> toIdentification() => {
    'species_id': speciesId,
    'confidence': confidence,
    'verdict': verdict.title,
    'is_demo': isDemo,
  };

  Map<String, dynamic> toJson() => {
    'time': time.toIso8601String(),
    'source': source.name,
    'verdict': verdict.code,
    'demo': isDemo,
    'species': speciesId,
    'name': name,
    'latin': scientificName,
    'confidence': confidence,
    'photo': photoPath,
  };

  static LastCapture? tryParse(Map<String, dynamic>? json) {
    if (json == null) return null;
    try {
      return LastCapture(
        time: DateTime.parse(json['time'] as String),
        source: CaptureSource.values.asNameMap()[json['source']] ?? CaptureSource.photo,
        verdict: Verdict.fromCode(json['verdict'] as int),
        isDemo: json['demo'] as bool? ?? false,
        speciesId: json['species'] as int?,
        name: json['name'] as String?,
        scientificName: json['latin'] as String?,
        confidence: (json['confidence'] as num?)?.toDouble(),
        photoPath: json['photo'] as String?,
      );
    } catch (_) {
      return null; // an unreadable record is simply no capture
    }
  }
}
