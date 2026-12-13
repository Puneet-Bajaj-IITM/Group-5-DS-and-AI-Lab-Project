import 'dart:convert';

import 'bm25.dart';
import 'py_text.dart';
import 'text_util.dart';

/// One passage of the knowledge pack (a row of data/rag/build/chunks.jsonl).
class Chunk {
  Chunk.fromJson(Map<String, dynamic> json)
    : chunkId = json['chunk_id'] as String,
      text = json['text'] as String,
      embedText = (json['embed_text'] as String?) ?? json['text'] as String,
      sourceId = json['source_id'] as String? ?? '',
      sourceName = json['source_name'] as String? ?? '',
      sourceUrl = json['source_url'] as String? ?? '',
      published = json['published'] as String? ?? '',
      pageStart = json['page_start'] as int?,
      sectionPath = (json['section_path'] as List? ?? const []).cast<String>(),
      status = json['status'] as String? ?? '',
      audience = json['audience'] as String? ?? '',
      language = json['language'] as String? ?? '',
      authority = json['authority'] as String? ?? '',
      topics = (json['topics'] as List? ?? const []).cast<String>(),
      speciesIds = (json['species_ids'] as List? ?? const []).cast<int>(),
      riskFlags = (json['risk_flags'] as List? ?? const []).cast<String>(),
      textSha256 = json['text_sha256'] as String? ?? '';

  final String chunkId, text, embedText, sourceId, sourceName, sourceUrl, published;
  final int? pageStart;
  final List<String> sectionPath;
  final String status, audience, language, authority;
  final List<String> topics;
  final List<int> speciesIds;
  final List<String> riskFlags;
  final String textSha256;
}

/// A row of data/rag/species_aliases.csv.
class AliasRow {
  const AliasRow(this.alias, this.species, this.kind);
  final String alias, species, kind;
}

/// The offline knowledge pack (assets/chat/knowledge.json): every chunk, the pinned first-aid cards and the
/// species aliases. BM25 is built over ALL chunks (IDF uses the whole corpus); filters apply after scoring.
class KnowledgePack {
  KnowledgePack._(this.chunks, this.cards, this.aliases, this.nChunks, this.chunksDigest, this.bm25)
    : byId = {for (final chunk in chunks) chunk.chunkId: chunk};

  /// Decodes the JSON text and builds the BM25 index. This is CPU work: call it through `compute`.
  factory KnowledgePack.parse(String source) {
    final data = jsonDecode(source) as Map<String, dynamic>;
    if (data['format'] != 1) throw FormatException('Unknown knowledge pack format ${data['format']}');
    final chunks = [for (final row in data['chunks'] as List) Chunk.fromJson(row as Map<String, dynamic>)];
    final params = data['bm25'] as Map<String, dynamic>;
    final bm25 = Bm25Okapi(
      [for (final chunk in chunks) tokenize(chunk.embedText)],
      k1: (params['k1'] as num).toDouble(),
      b: (params['b'] as num).toDouble(),
      epsilon: (params['epsilon'] as num).toDouble(),
    );
    final built = data['built_from'] as Map<String, dynamic>;
    return KnowledgePack._(
      chunks,
      [for (final card in data['pinned_cards'] as List) Map<String, dynamic>.of(card as Map<String, dynamic>)],
      [
        for (final row in data['species_aliases'] as List)
          AliasRow(row['alias'] as String, row['species'] as String, row['kind'] as String),
      ],
      built['n_chunks'] as int,
      built['chunks_digest'] as String,
      bm25,
    );
  }

  final List<Chunk> chunks;
  final Map<String, Chunk> byId;

  /// Pinned first-aid cards, already resolved (text, source_name, source_url, page), in display order.
  final List<Map<String, dynamic>> cards;
  final List<AliasRow> aliases;
  final int nChunks;
  final String chunksDigest;
  final Bm25Okapi bm25;
}

/// Hit filters (`index.Filters`): lay-reader audiences and current documents by default.
class Filters {
  const Filters({
    this.audiences = const {'public', 'policy', 'legal'},
    this.statuses = const {'current'},
    this.languages,
    this.sourceIds,
    this.excludeRiskFlags = const {},
    this.excludeOnlyTopics = const {},
  });

  final Set<String> audiences, statuses;
  final Set<String>? languages, sourceIds;
  final Set<String> excludeRiskFlags;

  /// A passage is left out when it has topics and every one of them is in this set (the default leaves out none).
  final Set<String> excludeOnlyTopics;

  /// These filters, also leaving out passages that are only about [topics].
  Filters excludingOnlyTopics(Set<String> topics) => Filters(
    audiences: audiences,
    statuses: statuses,
    languages: languages,
    sourceIds: sourceIds,
    excludeRiskFlags: excludeRiskFlags,
    excludeOnlyTopics: {...excludeOnlyTopics, ...topics},
  );

  bool allows(Chunk chunk) =>
      audiences.contains(chunk.audience) &&
      statuses.contains(chunk.status) &&
      (languages == null || languages!.contains(chunk.language)) &&
      (sourceIds == null || sourceIds!.contains(chunk.sourceId)) &&
      !chunk.riskFlags.any(excludeRiskFlags.contains) &&
      !(excludeOnlyTopics.isNotEmpty && chunk.topics.isNotEmpty && chunk.topics.every(excludeOnlyTopics.contains));
}

class Hit {
  Hit(this.chunk, this.score, this.bm25Rank, this.boosts);
  final Chunk chunk;
  final double score;
  final int? bm25Rank;
  final Map<String, double> boosts;
}

const authorityPrior = {
  'national_official': 1.10,
  'international_official': 1.06,
  'taxonomic_authority': 1.0,
  'journal': 1.0,
  'academic': 0.98,
  'community': 0.92,
  'aggregator_open': 0.9,
  'aggregator': 0.85,
};
const speciesBoost = 1.25;
const topicBoost = 1.12;

/// The source of the species cards (one short card per species). A card is only a candidate when the question is
/// about that species: without one, the short cards would crowd out the guidance documents on general questions.
const speciesCardSource = 'S42';

extension KnowledgeSearch on KnowledgePack {
  /// `HybridIndex.search(..., mode="bm25")`: BM25 over the allowed chunks, rank-fused with an empty dense list
  /// (so a hit scores 1/(60+rank)), then authority, species and topic boosts, ties broken by chunk id.
  List<Hit> search(
    String query, {
    int k = 6,
    Filters filters = const Filters(),
    Iterable<int> speciesIds = const [],
    Iterable<String> topics = const [],
    int pool = 40,
    bool rerank = true,
  }) {
    final speciesSet = speciesIds.toSet();
    final allowed = [
      for (final chunk in chunks)
        filters.allows(chunk) &&
            (chunk.sourceId != speciesCardSource || chunk.speciesIds.any(speciesSet.contains)),
    ];
    if (!allowed.contains(true) || pyStrip(query).isEmpty) return [];
    final tokens = tokenize(query);
    final raw = tokens.isEmpty ? List<double>.filled(chunks.length, 0.0) : bm25.getScores(tokens);
    final scores = [for (var i = 0; i < raw.length; i++) allowed[i] ? raw[i] : double.negativeInfinity];
    // np.argsort(-scores): best first. Equal scores keep index order.
    final order = List<int>.generate(scores.length, (i) => i)
      ..sort((a, b) {
        final byScore = scores[b].compareTo(scores[a]);
        return byScore != 0 ? byScore : a.compareTo(b);
      });
    final bm25Order = [
      for (final i in order.take(pool))
        if (scores[i] > 0) i,
    ];
    final topicSet = topics.toSet();
    final hits = <Hit>[];
    for (var rank = 1; rank <= bm25Order.length; rank++) {
      final chunk = chunks[bm25Order[rank - 1]];
      var score = 1 / (60 + rank);
      final boosts = <String, double>{};
      if (rerank) {
        final prior = authorityPrior[chunk.authority] ?? 1.0;
        if (prior != 1.0) boosts['authority'] = prior;
        if (speciesSet.isNotEmpty && chunk.speciesIds.any(speciesSet.contains)) boosts['species'] = speciesBoost;
        if (topicSet.isNotEmpty && chunk.topics.any(topicSet.contains)) boosts['topic'] = topicBoost;
        for (final value in boosts.values) {
          score *= value;
        }
      }
      hits.add(Hit(chunk, score, rank, boosts));
    }
    hits.sort((a, b) {
      final byScore = b.score.compareTo(a.score);
      return byScore != 0 ? byScore : a.chunk.chunkId.compareTo(b.chunk.chunkId);
    });
    return hits.take(k).toList();
  }
}
