import 'dart:math' as math;

/// BM25Okapi exactly as rank_bm25 0.2.2 computes it (the reference index uses its defaults), including the
/// floor that replaces negative IDF values by `epsilon * average_idf`.
class Bm25Okapi {
  Bm25Okapi(List<List<String>> corpus, {this.k1 = 1.5, this.b = 0.75, this.epsilon = 0.25}) {
    final nd = <String, int>{}; // insertion-ordered, like the Python dict
    var totalLength = 0;
    for (final document in corpus) {
      docLen.add(document.length);
      totalLength += document.length;
      final frequencies = <String, int>{};
      for (final word in document) {
        frequencies[word] = (frequencies[word] ?? 0) + 1;
      }
      docFreqs.add(frequencies);
      for (final word in frequencies.keys) {
        nd[word] = (nd[word] ?? 0) + 1;
      }
    }
    corpusSize = corpus.length;
    avgdl = totalLength / corpusSize;
    var idfSum = 0.0;
    final negative = <String>[];
    nd.forEach((word, freq) {
      final value = math.log(corpusSize - freq + 0.5) - math.log(freq + 0.5);
      idf[word] = value;
      idfSum += value;
      if (value < 0) negative.add(word);
    });
    averageIdf = idfSum / idf.length;
    final floor = epsilon * averageIdf;
    for (final word in negative) {
      idf[word] = floor;
    }
  }

  final double k1, b, epsilon;
  final List<int> docLen = [];
  final List<Map<String, int>> docFreqs = [];
  final Map<String, double> idf = {};
  late final int corpusSize;
  late final double avgdl;
  late final double averageIdf;

  /// One score per document. Repeated query words count once each, like the reference.
  List<double> getScores(List<String> query) {
    final score = List<double>.filled(corpusSize, 0.0);
    for (final q in query) {
      final weight = idf[q];
      if (weight == null || weight == 0) continue;
      for (var i = 0; i < corpusSize; i++) {
        final freq = docFreqs[i][q];
        if (freq == null) continue;
        score[i] += weight * (freq * (k1 + 1) / (freq + k1 * (1 - b + b * docLen[i] / avgdl)));
      }
    }
    return score;
  }
}
