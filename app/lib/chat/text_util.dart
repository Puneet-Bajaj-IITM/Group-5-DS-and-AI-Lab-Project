/// Shared lexical helpers: tokenizer for BM25 and content-word overlap for grounding checks.
/// Port of src/serpentguard/rag/textutil.py.
library;

import 'py_text.dart';

final Set<String> stopwords = (r'''
a about above after again against all am an and any are as at be because been before being below between both but
by can could did do does doing down during each few for from further had has have having he her here hers him his
how i if in into is it its itself just me more most my no nor not now of off on once only or other our ours out over
own same she should so some such than that the their theirs them then there these they this those through to too
under until up very was we were what when where which while who whom why will with would you your yours im ive
dont didnt doesnt isnt cant got get gets also okay ok please yes one ones around along across onto upon toward
towards within without may might must shall per via etc eg ie
''')
    .split(RegExp(r'\s+'))
    .where((word) => word.isNotEmpty)
    .toSet();

/// Lower-case content words with a light plural strip. The same rule is used for indexing and queries.
List<String> tokenize(String text) {
  text = text.replaceAll("'", '').replaceAll('’', '');
  final spaced = StringBuffer();
  for (final rune in text.runes) {
    if (pyIsAlnum(rune)) {
      spaced.write(rune < 128 ? String.fromCharCode(rune | (rune >= 65 && rune <= 90 ? 32 : 0)) : pyLower(String.fromCharCode(rune)));
    } else {
      spaced.write(' ');
    }
  }
  final tokens = <String>[];
  for (final word in spaced.toString().split(' ')) {
    if (word.isEmpty || stopwords.contains(word)) continue;
    final length = word.length == word.runes.length ? word.length : pyLen(word);
    tokens.add(length > 4 && word.endsWith('s') && !word.endsWith('ss') ? word.substring(0, word.length - 1) : word);
  }
  return tokens;
}

Set<String> contentWords(String text) =>
    {for (final word in tokenize(text)) if (pyLen(word) > 2 && !pyIsDigit(word)) word};

/// Share of the claim's content words that also occur in the evidence (a cheap grounding signal).
double overlapRatio(String claim, String evidence) {
  final claimWords = contentWords(claim);
  if (claimWords.isEmpty) return 1.0;
  final evidenceWords = contentWords(evidence);
  return claimWords.where(evidenceWords.contains).length / claimWords.length;
}
